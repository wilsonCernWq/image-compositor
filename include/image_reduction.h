/* Copyright 2017 Stanford University, NVIDIA Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */



#ifndef image_reduction_h
#define image_reduction_h

//#define TRACE_TASKS

//tracing for debug
#if 0
#define __TRACE {char hostname[512];gethostname(hostname,sizeof(hostname));char buffer[1024];sprintf(buffer, "%s %s:%d %s pid %d\n",hostname,__FILE__,__LINE__,__FUNCTION__,getpid());std::cout<<buffer;fflush(stdout);}
#else
#define __TRACE
#endif

#ifdef __APPLE__
#include <OpenGL/OpenGL.h>
#include <OpenGL/gl.h>
#else
#include <GL/gl.h>
#endif

#include <iostream>
#include <memory>
#include <sstream>
#include <mutex>
#include <type_traits>
#include <unistd.h>
#include <assert.h>

#include "KDTree.hpp"


namespace Legion {
  namespace Visualization {

    struct BlendState {
      GLenum source;
      GLenum destination;
      GLenum equation;
      GLfloat constantColor[4];
    };
    static_assert(std::is_trivially_copyable<BlendState>::value,
                  "BlendState must be safe to serialize");

    struct ProjectionArguments {
      int multiplier;
      int offset;
      int numBounds;

      int projectLayer(int taskLayer) const {
        const int projected = taskLayer * multiplier + offset;
        return ((numBounds == 0) || (projected < numBounds)) ?
            projected : taskLayer;
      }
    };
    static_assert(std::is_trivially_copyable<ProjectionArguments>::value,
                  "ProjectionArguments must be safe to serialize");

    struct FragmentOrderInfo {
      Rect<image_region_dimensions> worldSpaceBounds;
      unsigned level;
      bool valid;
    };
    static_assert(std::is_trivially_copyable<FragmentOrderInfo>::value,
                  "FragmentOrderInfo must be safe to serialize");

    class ImageReduction {

    private:

      typedef struct {
        int width;
        int height;
        GLenum depthFunction;
        BlendState blendState;
        /* camera */
        bool cameraIsOrthographic;
        GLfloat cameraData[image_region_dimensions];
        FragmentOrderInfo fragments[2];
      } CompositeArguments;
      static_assert(std::is_trivially_copyable<CompositeArguments>::value,
                    "CompositeArguments must be safe to serialize");

      typedef struct {
        ImageDescriptor imageDescriptor;
        int t;
      } DisplayArguments;

    public:

      enum FieldIDs {
        FID_FIELD_R = 0,
        FID_FIELD_G,
        FID_FIELD_B,
        FID_FIELD_A,
        FID_FIELD_Z,
        FID_FIELD_USERDATA,
        FID_FIELD_COLOR, // used in coloring logical region
        FID_FIELD_EXTENT // used in extent logical region
      };

      typedef float PixelField;
      static const int numPixelFields = 6;//rgbazu
      typedef float SimulationBoundsCoordinate;
      typedef size_t Stride[ImageReduction::numPixelFields][image_region_dimensions];

      /**
       * Legacy entry point retained for source compatibility.  Task/projection
       * registration now happens lazily, per-instance, from the constructor
       * (see registerTasks()) using dynamic IDs, which requires a running
       * Runtime.  This call is now a no-op; do not remove existing call
       * sites, but no ordering with Runtime::start() is required any more.
       */
      static void preinitializeBeforeRuntimeStarts();

      /**
       * Legacy declaration retained for source compatibility.  This entry
       * point has no definition in the current implementation.
       */
      static void preregisterSimulationBounds(
          SimulationBoundsCoordinate *bounds, int numBounds);

      ImageReduction() = delete;
      ImageReduction(const ImageReduction&) = delete;
      ImageReduction& operator=(const ImageReduction&) = delete;
      ImageReduction(ImageReduction&&) = delete;
      ImageReduction& operator=(ImageReduction&&) = delete;
      /**
       * Construct an image reduction framework based on ImageDescriptor.
       *
       * @param imageDescriptor defines dimensions of current image
       * @param ctx Legion context
       * @param runtime  Legion runtime
       */
      ImageReduction(ImageDescriptor imageDescriptor,
        Context ctx,
        Runtime *runtime,
        MapperID mapperID);
      /**
       * Construct an image reduction framework based on an existing partition.
       *
       * @param partition defines an existing partition with one node per subregion
       * @param launch_space defines the simulation points that launch render tasks;
       *        pass this explicitly when the partition color space contains empty
       *        or otherwise non-renderable colors
       * @param imageDescriptor defines dimensions of current image
       * @param ctx Legion context
       * @param runtime  Legion runtime
       */
       ImageReduction(LogicalRegion region,
       LogicalPartition partition,
       IndexSpace launch_space,
       legion_field_id_t pFields[],
       int numPFields,
       ImageDescriptor imageDescriptor,
       Context context,
       Runtime *runtime,
       MapperID mapperID);

      /**
       * Destroy the controller-side state of an image reduction framework.
       * The Legion index spaces, field space, logical region, and partitions
       * created by the constructors are not destroyed here because the class
       * does not retain a valid destruction context.
       */
      virtual ~ImageReduction();

      /**
       * Perform a tree reduction.
       * Be sure to call either set_blend_func or set_depth_func first.
       */
      FutureMap reduceImagesOrthographic(Context context, float cameraDirection[image_region_dimensions]);
      FutureMap reduceImagesPerspective(Context context, float cameraLocation[image_region_dimensions]);
      /**
       * Move reduced image result to a display.
       *
       * @param t integer timestep
       */
      Future display(int t, Context context);

      /**
       * Provide the camera view matrix, typically from gluLookAt
       *
       * @param view a 4x4 homogeneous view matrix, typically from gluLookAt
       */
      void set_view_matrix(GLfloat view[]) {
        memcpy(mGlViewTransform, view, sizeof(mGlViewTransform));
      }

      /**
       * Define blend source and destination functions to use in subsequent reductions
       * (see glBlendFunc).
       *
       * @param sfactor source blend factor
       * @param dfactor destination blend factor
       */
      void set_blend_func(GLenum sfactor, GLenum dfactor) {
        mBlendState.source = sfactor;
        mBlendState.destination = dfactor;
      }

      /**
       * Specify the constant color to use with certain blend functions (see glBlendFunc)
       * @param red constant color
       * @param green constant color
       * @param blue constant color
       * @param alpha constant alpha
       */
      void set_blend_color(GLfloat red, GLfloat green, GLfloat blue, GLfloat alpha) {
        mBlendState.constantColor[FID_FIELD_R] = red;
        mBlendState.constantColor[FID_FIELD_G] = green;
        mBlendState.constantColor[FID_FIELD_B] = blue;
        mBlendState.constantColor[FID_FIELD_A] = alpha;
      }

      /**
       * Specify the use with blending (this is not common, see glBlendEquation)
       * @param mode must be one of GL_FUNC_ADD, GL_FUNC_SUBTRACT, GL_FUNC_REVERSE_SUBTRACT, GL_MIN, GL_MAX
       */
      void set_blend_equation(GLenum mode) {
        assert(mode == GL_FUNC_ADD || mode == GL_FUNC_SUBTRACT || mode == GL_FUNC_REVERSE_SUBTRACT || mode == GL_MIN || mode == GL_MAX);
        mBlendState.equation = mode;
      }

      /**
       * Define a depth operator to use in subsequent reductions.
       * For definition of depth factors (see glDepthFunc).
       * @param func depth comparison factor
       */
      void set_depth_func(GLenum func){ mDepthFunction = func; }


      /**
       * Utility function to provide descriptive output for messages.
       *
       * @param task Legion task pointer
       */
      static std::string describe_task(const Task *task) {
        char hostname[128] = { 0 };
        if(hostname[0] == '\0') gethostname(hostname, sizeof(hostname));
        std::ostringstream output;
        output << hostname << " ";
        output << task->get_task_name() << " "
        << task->task_id << " "
        << task->get_unique_id()
        << " pid " << getpid()
        << " " << hostname
        << " (" << task->index_point.point_data[0]
        << ", " << task->index_point.point_data[1]
        << ", " << task->index_point.point_data[2]
        << ")"
        ;
        return output.str();
      }
      /**
       * obtain the compositeImage domain, useful for index launches
       */
      Domain compositeImageDomain() const {
        return mCompositeImageDomain;
      }
      /*
       * obtain the compositeImage partition
       */
      LogicalPartition compositeImagePartition() const {
        return mCompositeImagePartition;
      }
      /*
       * obtain the compositeImage color space
       */
      Domain compositeImageColorSpace() const {
        return mCompositeImageColorSpace;
      }
      /**
       * obtain the renderImage domain, useful for index launches
       */
      Domain renderImageDomain() const {
        return mRenderImageDomain;
      }
      /**
       * obtain the renderImage partition
       */
      LogicalPartition renderImagePartition() const {
        return mRenderImagePartition;
      }
      /*
       * obtain the renderImage color space
       */
      Domain renderImageColorSpace() const {
        return mRenderImageColorSpace;
      }
      /**
       * obtain the source image index space
       **/
      IndexSpace sourceIndexSpace() const {
        return mSourceIndexSpace;
      }
      /**
       * obtain the source image logical region
       */
      LogicalRegion sourceImage() const {
        return mSourceImage;
      }
      /**
       * obtain the source image fields
       **/
      void sourceImageFields(Context context, legion_field_id_t imageFields[]) const {
        std::vector<FieldID> fields;
        mRuntime->get_field_space_fields(context, mSourceImageFields, fields);
        for(unsigned i = 0; i < fields.size(); ++i) {
          imageFields[i] = fields[i];
        }
      }
      /**
       * obtain the image descriptor, pass this to the mapper
       */
      ImageDescriptor imageDescriptor() const {
        return mImageDescriptor;
      }

      /**
       * Launcher utility over compositor domain.
       */
      Legion::FutureMap launch_task_composite_domain(
      unsigned taskID,
      Runtime* runtime,
      Context context,
      void* argsBuffer,
      int totalArgLen,
      bool blocking);


      static void display_task(const Task *task,
                               const std::vector<PhysicalRegion> &regions,
                               Context ctx, Runtime *runtime);

      static int numTreeLevels(ImageDescriptor imageDescriptor);
      static int numTreeLevels(int numImageLayers);

      static void composite_task(const Task *task,
                                 const std::vector<PhysicalRegion> &regions,
                                 Context ctx, Runtime *runtime);

      static FieldSpace imageFields(Context context);


    protected:

      class CompositeProjectionFunctor : public ProjectionFunctor {
      public:
        virtual LogicalRegion project(LogicalPartition upper_bound,
                                      const DomainPoint &point,
                                      const Domain &launch_domain,
                                      const void *args,
                                      size_t size) override {
          assert(args != nullptr);
          assert(size == sizeof(ProjectionArguments));
          const ProjectionArguments &projection =
            *static_cast<const ProjectionArguments*>(args);
          DomainPoint remappedPoint = point;
          remappedPoint[2] = projection.projectLayer(point[2]);

          return Legion::Runtime::get_runtime()->get_logical_subregion_by_color(
              upper_bound, remappedPoint);
        }

        virtual bool is_exclusive(void) const override { return true; }
        virtual unsigned get_depth(void) const override { return 0; }
        virtual bool is_functional(void) const override { return true; }
      };

      void initializeViewMatrix();
      void createTreeDomains(int numTreeLevels);
      void createImageRegion(IndexSpace& indexSpace, LogicalRegion &region,
                             Domain &domain, FieldSpace& fields,
                             Context context);
      void partitionImageByImageDescriptor(LogicalRegion image, Context ctx, Runtime* runtime, ImageDescriptor imageDescriptor);
      void partitionImageByKDTree(LogicalRegion image, LogicalPartition sourcePartition, Context ctx, Runtime* runtime, ImageDescriptor imageDescriptor);

      void buildKDTrees(ImageDescriptor imageDescriptor, Context ctx, Runtime *runtime);

      KDNode<image_region_dimensions, long long int>*
      findFragmentInKDTree(const Rect<image_region_dimensions> &fragment) const;

      static bool flipRegions(const FragmentOrderInfo &fragment0,
                              const FragmentOrderInfo &fragment1,
                              bool cameraIsOrthographic,
                              const float cameraData[image_region_dimensions]);

      FragmentOrderInfo fragmentOrderInfo(int layer) const;

      void registerTasks();

      static void addImageFieldsToRequirement(RegionRequirement &req);


      FutureMap launchTreeReduction(ImageDescriptor imageDescriptor, int treeLevel,
                                    GLenum depthFunc,
                                    int compositeTaskID, LogicalPartition sourceFragmentPartition, LogicalRegion image,
                                    Runtime* runtime, Context context,
                                    bool cameraIsOrthographic, float cameraData[image_region_dimensions]);


      ImageDescriptor mImageDescriptor;
      Runtime *mRuntime;
      IndexSpace mSourceIndexSpace;
      LogicalRegion mSourceImage;
      FieldSpace mSourceImageFields;
      Domain mSourceImageDomain;
      Domain mCompositeImageDomain;
      Domain mCompositeImageColorSpace;
      LogicalPartition mCompositeImagePartition;
      Domain mRenderImageDomain;
      Domain mRenderImageColorSpace;
      LogicalPartition mRenderImagePartition;
      GLenum mDepthFunction;
      MapperID mMapperID;
      std::vector<Domain> mHierarchicalTreeDomain;
      static const int numMatrixElements4x4 = 16;
      GLfloat mGlViewTransform[numMatrixElements4x4];
      BlendState mBlendState;
      std::unique_ptr<KDTree<image_region_dimensions, long long int>> mSimulationKDTree;
      std::unique_ptr<KDTree<image_region_dimensions, long long int>> mImageKDTree;

    public:
      static TaskID mCompositeTaskID;
      static TaskID mDisplayTaskID;
      static ProjectionID mCompositeProjectionID;
    };

  }
}

#endif /* image_reduction_h */
