/*
 * Standalone Legion integration test for two simultaneously-live,
 * partition-backed ImageReduction objects.
 */

#include "image_reduction_mapper.h"
#include "legion_visualization.h"

#include <GL/gl.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace Legion;
using namespace Legion::Visualization;

// ImageReductionMapper references this symbol when it considers placing the
// simulation input for the application's render task.
int gRenderTaskID = 100001;

namespace {

enum TaskIDs : TaskID {
  TOP_LEVEL_TASK_ID = 100000,
  RENDER_TASK_ID,
  VERIFY_TASK_ID,
};

enum SimulationFieldIDs : FieldID {
  FID_SIMULATION_VALUE = 100,
};

struct SimulationPartition {
  IndexSpace parent_index_space;
  IndexSpace color_space;
  IndexPartition index_partition;
  FieldSpace field_space;
  LogicalRegion region;
  LogicalPartition partition;
};

struct SessionSpec {
  char name;
  int session_id;
  int width;
  int height;
  int layers;
  GLenum depth_function;
  GLenum blend_source;
  GLenum blend_destination;
  GLenum blend_equation;
  float blend_color[4];
  bool perspective;
  float camera[image_region_dimensions];
};

struct RenderArguments {
  int session_id;
  int frame;
  int width;
  int height;
};

struct VerifyArguments {
  int session_id;
  int frame;
  int width;
  int height;
  int layers;
};

struct SubmittedReduction {
  FutureMap render;
  FutureMap reduction;
};

struct SubmittedVerification {
  Future verification;
};

[[noreturn]] void fatal(const std::string& message) {
  std::fprintf(stderr, "MULTI_INSTANCE_TEST_FAIL: %s\n", message.c_str());
  std::fflush(stderr);
  std::abort();
}

void require(bool condition, const std::string& message) {
  if (!condition)
    fatal(message);
}

float pixel_value(int session_id, int frame, int layer, int field) {
  // Exactly representable binary fractions keep this comparison deterministic.
  const float session = session_id == 1 ? 0.125f : 0.625f;
  return session + 0.03125f * static_cast<float>(frame) +
         0.0078125f * static_cast<float>(layer) +
         0.0009765625f * static_cast<float>(field);
}

float depth_value(int session_id, int frame, int layer) {
  return static_cast<float>(session_id * 100 + frame * 10 + layer);
}

float userdata_value(int session_id, int frame, int layer) {
  return static_cast<float>(session_id * 10000 + frame * 100 + layer);
}

float expected_color_value(int session_id, int frame, int layers, int field) {
  if (session_id == 1) {
    static const float constant_color[4] = {
        0.5f, 0.25f, 0.125f, 0.5f};
    float sum = 0.0f;
    for (int layer = 0; layer < layers; ++layer)
      sum += pixel_value(session_id, frame, layer, field);
    // A has four layers and a balanced two-level tree.  Every level uses
    // CONSTANT_COLOR for both operands with ADD, hence c^2 * sum(layers).
    const float result = sum * constant_color[field] * constant_color[field];
    require(result >= 0.0f && result <= 1.0f,
            "A reference unexpectedly depends on compositor clamping");
    return result;
  }

  // B uses ONE/ONE with MAX.  Its generated values increase by layer, so the
  // two-layer result is the highest layer, independent of camera ordering.
  return pixel_value(session_id, frame, layers - 1, field);
}

float expected_result_field(int session_id, int frame, int layers, int field) {
  if (field < 4)
    return expected_color_value(session_id, frame, layers, field);
  if (field == ImageReduction::FID_FIELD_Z)
    return depth_value(session_id, frame, 0);
  return userdata_value(session_id, frame, 0);
}

void add_image_fields(RegionRequirement& requirement) {
  requirement.add_field(ImageReduction::FID_FIELD_R);
  requirement.add_field(ImageReduction::FID_FIELD_G);
  requirement.add_field(ImageReduction::FID_FIELD_B);
  requirement.add_field(ImageReduction::FID_FIELD_A);
  requirement.add_field(ImageReduction::FID_FIELD_Z);
  requirement.add_field(ImageReduction::FID_FIELD_USERDATA);
}

SimulationPartition create_simulation_partition(
    Runtime* runtime, Context context, const SessionSpec& spec) {
  SimulationPartition result;

  Rect<3> parent_bounds;
  std::map<DomainPoint, Domain> domains;
  Rect<3> color_bounds;

  if (spec.name == 'A') {
    // Four world-space blocks in row-major color order.
    parent_bounds = Rect<3>(Point<3>(0, 0, 0), Point<3>(7, 7, 3));
    color_bounds = Rect<3>(Point<3>(0, 0, 0), Point<3>(1, 1, 0));
    for (int y = 0; y < 2; ++y) {
      for (int x = 0; x < 2; ++x) {
        const Point<3> color(x, y, 0);
        domains[DomainPoint(color)] = Domain(Rect<3>(
            Point<3>(x * 4, y * 4, 0),
            Point<3>(x * 4 + 3, y * 4 + 3, 3)));
      }
    }
  } else {
    // Two colors intentionally map to world-space blocks in reverse order.
    // This exercises a different KD ordering from A.
    parent_bounds = Rect<3>(Point<3>(20, 0, -2), Point<3>(24, 7, 2));
    color_bounds = Rect<3>(Point<3>(0, 0, 0), Point<3>(0, 1, 0));
    domains[DomainPoint(Point<3>(0, 0, 0))] = Domain(
        Rect<3>(Point<3>(20, 4, -2), Point<3>(24, 7, 2)));
    domains[DomainPoint(Point<3>(0, 1, 0))] = Domain(
        Rect<3>(Point<3>(20, 0, -2), Point<3>(24, 3, 2)));
  }

  result.parent_index_space = runtime->create_index_space(
      context, Domain(parent_bounds), 0,
      (std::string("multi-instance/") + spec.name + "/simulation-index-space").c_str());
  result.color_space = runtime->create_index_space(
      context, Domain(color_bounds), 0,
      (std::string("multi-instance/") + spec.name + "/color-space").c_str());
  result.field_space = runtime->create_field_space(
      context,
      (std::string("multi-instance/") + spec.name + "/simulation-fields").c_str());
  FieldAllocator allocator = runtime->create_field_allocator(context,
                                                              result.field_space);
  const FieldID allocated = allocator.allocate_field(
      sizeof(float), FID_SIMULATION_VALUE, 0, false,
      (std::string("multi-instance/") + spec.name + "/simulation-value").c_str());
  require(allocated == FID_SIMULATION_VALUE,
          "simulation field allocator returned an unexpected FieldID");

  result.region = runtime->create_logical_region(
      context, result.parent_index_space, result.field_space,
      false,
      (std::string("multi-instance/") + spec.name + "/simulation-region").c_str());
  result.index_partition = runtime->create_partition_by_domain(
      context, result.parent_index_space, domains, result.color_space,
      true, DISJOINT_COMPLETE_KIND, AUTO_GENERATE_ID,
      (std::string("multi-instance/") + spec.name + "/simulation-partition").c_str());
  result.partition = runtime->get_logical_partition(
      context, result.region, result.index_partition);

  const float initial_value = static_cast<float>(spec.session_id);
  runtime->fill_field(context, result.region, result.region,
                      FID_SIMULATION_VALUE, initial_value);

  return result;
}

void destroy_simulation_partition(Runtime* runtime, Context context,
                                  const SimulationPartition& simulation) {
  runtime->destroy_logical_region(context, simulation.region);
  runtime->destroy_field_space(context, simulation.field_space);
  runtime->destroy_index_partition(context, simulation.index_partition);
  runtime->destroy_index_space(context, simulation.color_space);
  runtime->destroy_index_space(context, simulation.parent_index_space);
}

LogicalRegion result_plane(Runtime* runtime, Context context,
                           const ImageReduction& reduction) {
  return runtime->get_logical_subregion_by_color(
      reduction.compositeImagePartition(), DomainPoint(Point<3>(0, 0, 0)));
}

SubmittedReduction submit_reduction(Runtime* runtime, Context context,
                                    ImageReduction& reduction,
                                    const SessionSpec& spec, int frame) {
  const RenderArguments render_args = {
      spec.session_id, frame, spec.width, spec.height};
  const std::string render_provenance =
      std::string("image-compositor.multi-instance/session=") + spec.name +
      "/stage=render/frame=" + std::to_string(frame);
  IndexTaskLauncher render_launcher(
      RENDER_TASK_ID, reduction.renderImageDomain(),
      TaskArgument(&render_args, sizeof(render_args)), ArgumentMap(),
      Predicate::TRUE_PRED, false, 0, 0, UntypedBuffer(),
      render_provenance.c_str());
  RegionRequirement simulation_requirement(
      reduction.imageDescriptor().simulationLogicalPartition, 0,
      READ_ONLY, EXCLUSIVE,
      reduction.imageDescriptor().simulationLogicalRegion);
  simulation_requirement.add_field(FID_SIMULATION_VALUE);
  render_launcher.add_region_requirement(simulation_requirement);

  RegionRequirement image_requirement(
      reduction.renderImagePartition(), 0, WRITE_DISCARD, EXCLUSIVE,
      reduction.sourceImage());
  add_image_fields(image_requirement);
  render_launcher.add_region_requirement(image_requirement);
  FutureMap render = runtime->execute_index_space(context, render_launcher);

  FutureMap composite;
  if (spec.perspective) {
    float camera[image_region_dimensions];
    for (int i = 0; i < image_region_dimensions; ++i)
      camera[i] = spec.camera[i];
    composite = reduction.reduceImagesPerspective(context, camera);
  } else {
    float camera[image_region_dimensions];
    for (int i = 0; i < image_region_dimensions; ++i)
      camera[i] = spec.camera[i];
    composite = reduction.reduceImagesOrthographic(context, camera);
  }

  return SubmittedReduction{render, composite};
}

SubmittedVerification submit_verification(Runtime* runtime, Context context,
                                          ImageReduction& reduction,
                                          const SessionSpec& spec, int frame) {
  const VerifyArguments verify_args = {
      spec.session_id, frame, spec.width, spec.height, spec.layers};
  const std::string verify_provenance =
      std::string("image-compositor.multi-instance/session=") + spec.name +
      "/stage=verify/frame=" + std::to_string(frame);
  TaskLauncher verify_launcher(
      VERIFY_TASK_ID, TaskArgument(&verify_args, sizeof(verify_args)),
      Predicate::TRUE_PRED, 0, 0, UntypedBuffer(), verify_provenance.c_str());
  RegionRequirement verify_requirement(
      result_plane(runtime, context, reduction), READ_ONLY, EXCLUSIVE,
      reduction.sourceImage());
  add_image_fields(verify_requirement);
  verify_launcher.add_region_requirement(verify_requirement);
  Future verification = runtime->execute_task(context, verify_launcher);

  return SubmittedVerification{verification};
}

void render_task(const Task* task, const std::vector<PhysicalRegion>& regions,
                 Context context, Runtime* runtime) {
  (void)context;
  (void)runtime;
  require(task->arglen == sizeof(RenderArguments),
          "render task received malformed arguments");
  require(regions.size() == 2,
          "render task expected simulation and image regions");
  const RenderArguments args = *static_cast<const RenderArguments*>(task->args);

  const FieldAccessor<READ_ONLY, float, 3> simulation(
      regions[0], FID_SIMULATION_VALUE);
  const Rect<3> simulation_bounds = regions[0].get_bounds<3, coord_t>().bounds;
  // Touch the partition-backed simulation region.  The value is also checked
  // to catch accidental cross-instance region wiring.
  const float simulation_value = simulation[simulation_bounds.lo];
  require(simulation_value == static_cast<float>(args.session_id),
          "render task observed another instance's simulation partition");

  const Rect<3> bounds = regions[1].get_bounds<3, coord_t>().bounds;
  const int layer = static_cast<int>(bounds.lo[2]);
  require(bounds.lo[2] == bounds.hi[2],
          "render image subregion is not a single layer");
  require(bounds.lo[0] == 0 && bounds.lo[1] == 0,
          "render image has an unexpected lower bound");
  require(bounds.hi[0] == args.width - 1 &&
              bounds.hi[1] == args.height - 1,
          "render image dimensions do not match this instance");

  FieldAccessor<WRITE_DISCARD, float, 3> r(
      regions[1], ImageReduction::FID_FIELD_R);
  FieldAccessor<WRITE_DISCARD, float, 3> g(
      regions[1], ImageReduction::FID_FIELD_G);
  FieldAccessor<WRITE_DISCARD, float, 3> b(
      regions[1], ImageReduction::FID_FIELD_B);
  FieldAccessor<WRITE_DISCARD, float, 3> a(
      regions[1], ImageReduction::FID_FIELD_A);
  FieldAccessor<WRITE_DISCARD, float, 3> z(
      regions[1], ImageReduction::FID_FIELD_Z);
  FieldAccessor<WRITE_DISCARD, float, 3> userdata(
      regions[1], ImageReduction::FID_FIELD_USERDATA);

  for (PointInRectIterator<3> point(bounds); point(); point++) {
    r[*point] = pixel_value(args.session_id, args.frame, layer, 0);
    g[*point] = pixel_value(args.session_id, args.frame, layer, 1);
    b[*point] = pixel_value(args.session_id, args.frame, layer, 2);
    a[*point] = pixel_value(args.session_id, args.frame, layer, 3);
    z[*point] = depth_value(args.session_id, args.frame, layer);
    userdata[*point] = userdata_value(args.session_id, args.frame, layer);
  }

  // Frame zero is the overlap-profiling phase.  A bounded CPU-work window
  // keeps every point task active long enough that two independently submitted
  // index launches have a stable overlap window.  There is intentionally no
  // cross-launch barrier: a bad mapper cannot deadlock the test indefinitely.
  // atomic_signal_fence prevents the compiler from deleting the test-only
  // accumulator.  Frame one remains a fast lifecycle check after A is gone.
  if (args.frame == 0) {
    const auto stop = std::chrono::steady_clock::now() +
                      std::chrono::milliseconds(30);
    unsigned long accumulator = static_cast<unsigned long>(
        args.session_id * 131 + layer);
    while (std::chrono::steady_clock::now() < stop) {
      accumulator = accumulator * 1664525UL + 1013904223UL;
      std::atomic_signal_fence(std::memory_order_seq_cst);
    }
    if (accumulator == 0)
      std::fprintf(stderr, "unreachable overlap accumulator: %lu\n", accumulator);
  }
}

int verify_task(const Task* task, const std::vector<PhysicalRegion>& regions,
                Context context, Runtime* runtime) {
  (void)context;
  (void)runtime;
  require(task->arglen == sizeof(VerifyArguments),
          "verify task received malformed arguments");
  require(regions.size() == 1, "verify task expected one result plane");
  const VerifyArguments args = *static_cast<const VerifyArguments*>(task->args);

  const Rect<3> bounds = regions[0].get_bounds<3, coord_t>().bounds;
  require(bounds.lo == Point<3>(0, 0, 0),
          "result plane has an unexpected lower bound");
  require(bounds.hi == Point<3>(args.width - 1, args.height - 1, 0),
          "result plane dimensions do not match this instance");

  const FieldAccessor<READ_ONLY, float, 3> r(
      regions[0], ImageReduction::FID_FIELD_R);
  const FieldAccessor<READ_ONLY, float, 3> g(
      regions[0], ImageReduction::FID_FIELD_G);
  const FieldAccessor<READ_ONLY, float, 3> b(
      regions[0], ImageReduction::FID_FIELD_B);
  const FieldAccessor<READ_ONLY, float, 3> a(
      regions[0], ImageReduction::FID_FIELD_A);
  const FieldAccessor<READ_ONLY, float, 3> z(
      regions[0], ImageReduction::FID_FIELD_Z);
  const FieldAccessor<READ_ONLY, float, 3> userdata(
      regions[0], ImageReduction::FID_FIELD_USERDATA);

  int failures = 0;
  for (PointInRectIterator<3> point(bounds); point(); point++) {
    const float expected_r = expected_result_field(
        args.session_id, args.frame, args.layers,
        ImageReduction::FID_FIELD_R);
    const float expected_g = expected_result_field(
        args.session_id, args.frame, args.layers,
        ImageReduction::FID_FIELD_G);
    const float expected_b = expected_result_field(
        args.session_id, args.frame, args.layers,
        ImageReduction::FID_FIELD_B);
    const float expected_a = expected_result_field(
        args.session_id, args.frame, args.layers,
        ImageReduction::FID_FIELD_A);
    // Slow blending changes RGBA only; Z/userdata in result layer zero remain
    // the render values from layer zero.
    const float expected_z = expected_result_field(
        args.session_id, args.frame, args.layers,
        ImageReduction::FID_FIELD_Z);
    const float expected_userdata = expected_result_field(
        args.session_id, args.frame, args.layers,
        ImageReduction::FID_FIELD_USERDATA);
    const float actual_r = r[*point];
    const float actual_g = g[*point];
    const float actual_b = b[*point];
    const float actual_a = a[*point];
    const float actual_z = z[*point];
    const float actual_userdata = userdata[*point];
    if (actual_r != expected_r || actual_g != expected_g ||
        actual_b != expected_b || actual_a != expected_a ||
        actual_z != expected_z || actual_userdata != expected_userdata) {
      if (failures < 4) {
        std::fprintf(
            stderr,
            "verification mismatch session=%d frame=%d point=(%lld,%lld,%lld) "
            "expected=(%.9g,%.9g,%.9g,%.9g,%.9g,%.9g) "
            "actual=(%.9g,%.9g,%.9g,%.9g,%.9g,%.9g)\n",
            args.session_id, args.frame,
            static_cast<long long>((*point)[0]),
            static_cast<long long>((*point)[1]),
            static_cast<long long>((*point)[2]),
            expected_r, expected_g, expected_b, expected_a, expected_z,
            expected_userdata, actual_r, actual_g, actual_b, actual_a,
            actual_z, actual_userdata);
      }
      ++failures;
    }
  }
  return failures;
}

void require_verification_passed(const SubmittedVerification& frame,
                                 const char* label) {
  const int failures = frame.verification.get_result<int>();
  if (failures != 0)
    fatal(std::string(label) + " reported " + std::to_string(failures) +
          " mismatched pixels");
}

void top_level_task(const Task* task,
                    const std::vector<PhysicalRegion>& regions,
                    Context context, Runtime* runtime) {
  (void)task;
  (void)regions;

  const SessionSpec spec_a = {
      'A', 1, 257, 129, 4,
      0, GL_CONSTANT_COLOR, GL_CONSTANT_COLOR, GL_FUNC_ADD,
      {0.5f, 0.25f, 0.125f, 0.5f},
      false, {0.0f, 0.0f, 1.0f}};
  const SessionSpec spec_b = {
      'B', 2, 193, 97, 2,
      0, GL_ONE, GL_ONE, GL_MAX,
      {0.75f, 0.625f, 0.5f, 0.375f},
      true, {22.0f, -10.0f, 20.0f}};

  SimulationPartition simulation_a = create_simulation_partition(
      runtime, context, spec_a);
  SimulationPartition simulation_b = create_simulation_partition(
      runtime, context, spec_b);

  legion_field_id_t simulation_fields[] = {FID_SIMULATION_VALUE};
  ImageDescriptor descriptor_a = {};
  descriptor_a.width = spec_a.width;
  descriptor_a.height = spec_a.height;
  descriptor_a.numImageLayers = spec_a.layers;
  ImageDescriptor descriptor_b = {};
  descriptor_b.width = spec_b.width;
  descriptor_b.height = spec_b.height;
  descriptor_b.numImageLayers = spec_b.layers;

  std::unique_ptr<ImageReduction> reduction_a(new ImageReduction(
      simulation_a.region, simulation_a.partition, simulation_a.color_space,
      simulation_fields, 1, descriptor_a, context, runtime, 0));
  std::unique_ptr<ImageReduction> reduction_b(new ImageReduction(
      simulation_b.region, simulation_b.partition, simulation_b.color_space,
      simulation_fields, 1, descriptor_b, context, runtime, 0));

  require(reduction_a->imageDescriptor().numImageLayers == spec_a.layers,
          "A constructor did not retain its launch-space layer count");
  require(reduction_b->imageDescriptor().numImageLayers == spec_b.layers,
          "B constructor did not retain its launch-space layer count");
  require(reduction_a->renderImageDomain().get_volume() ==
              static_cast<size_t>(spec_a.layers),
          "A render domain has the wrong volume");
  require(reduction_b->renderImageDomain().get_volume() ==
              static_cast<size_t>(spec_b.layers),
          "B render domain has the wrong volume");

  reduction_a->set_depth_func(spec_a.depth_function);
  reduction_a->set_blend_func(spec_a.blend_source, spec_a.blend_destination);
  reduction_a->set_blend_equation(spec_a.blend_equation);
  reduction_a->set_blend_color(
      spec_a.blend_color[0], spec_a.blend_color[1],
      spec_a.blend_color[2], spec_a.blend_color[3]);
  reduction_b->set_depth_func(spec_b.depth_function);
  reduction_b->set_blend_func(spec_b.blend_source, spec_b.blend_destination);
  reduction_b->set_blend_equation(spec_b.blend_equation);
  reduction_b->set_blend_color(
      spec_b.blend_color[0], spec_b.blend_color[1],
      spec_b.blend_color[2], spec_b.blend_color[3]);

  // Core requirement: submit both render/reduction pipelines before either
  // result is observed.  Do not insert waits between these two calls.
  const SubmittedReduction reduction_a0 = submit_reduction(
      runtime, context, *reduction_a, spec_a, 0);
  const SubmittedReduction reduction_b0 = submit_reduction(
      runtime, context, *reduction_b, spec_b, 0);

  // Wait only after both pipelines are outstanding.  This establishes an
  // unambiguous consumer boundary for the verifier while retaining concurrent
  // A/B execution.  The returned FutureMap is the final tree level and its
  // region dependences cover the previously launched levels.
  reduction_a0.reduction.wait_all_results();
  reduction_b0.reduction.wait_all_results();
  const SubmittedVerification verify_a0 = submit_verification(
      runtime, context, *reduction_a, spec_a, 0);
  const SubmittedVerification verify_b0 = submit_verification(
      runtime, context, *reduction_b, spec_b, 0);
  require_verification_passed(verify_a0, "A frame 0");
  require_verification_passed(verify_b0, "B frame 0");

  runtime->issue_execution_fence(context).get_void_result();
  reduction_a.reset();

  // A's destructor must not tear down B's projection/tree/blend state.
  const SubmittedReduction reduction_b1 = submit_reduction(
      runtime, context, *reduction_b, spec_b, 1);
  reduction_b1.reduction.wait_all_results();
  const SubmittedVerification verify_b1 = submit_verification(
      runtime, context, *reduction_b, spec_b, 1);
  require_verification_passed(verify_b1, "B frame 1 after destroying A");
  runtime->issue_execution_fence(context).get_void_result();
  reduction_b.reset();

  destroy_simulation_partition(runtime, context, simulation_a);
  destroy_simulation_partition(runtime, context, simulation_b);

  std::puts("MULTI_INSTANCE_TEST_PASS");
  std::fflush(stdout);
}

void create_mappers(Machine machine, Runtime* runtime,
                    const std::set<Processor>& local_processors) {
  for (const Processor processor : local_processors) {
    runtime->replace_default_mapper(
        new Legion::Visualization::ImageReductionMapper(
            runtime->get_mapper_runtime(), machine, processor),
        processor);
  }
}

}  // namespace

int main(int argc, char** argv) {
  ImageReduction::preinitializeBeforeRuntimeStarts();
  Runtime::set_top_level_task_id(TOP_LEVEL_TASK_ID);

  {
    TaskVariantRegistrar registrar(TOP_LEVEL_TASK_ID,
                                   "multi_instance_top_level");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    Runtime::preregister_task_variant<top_level_task>(
        registrar, "multi_instance_top_level");
  }
  {
    TaskVariantRegistrar registrar(RENDER_TASK_ID,
                                   "multi_instance_render");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant<render_task>(
        registrar, "multi_instance_render");
  }
  {
    TaskVariantRegistrar registrar(VERIFY_TASK_ID,
                                   "multi_instance_verify");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant<int, verify_task>(
        registrar, "multi_instance_verify");
  }

  Runtime::add_registration_callback(create_mappers);
  return Runtime::start(argc, argv);
}
