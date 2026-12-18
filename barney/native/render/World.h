// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/DeviceGroup.h"
#include "native/render/Sampler.h"
#include "native/light/EnvMap.h"
#include "native/light/DirLight.h"
#include "native/light/PointLight.h"
#include "native/light/QuadLight.h"

namespace BARNEY_NS {
  namespace native {

    struct LDGContext;
    struct DeviceMaterial;
    struct HostMaterial;

    /*! the rendering/path racing related part of a model that describes
      global render settings like light sources, background, envmap,
      etc

      iw - TODO probably want to mege this into LDGContext; this
      already has per-LDG sampler registry etc, so could/should also
      keep this data, too
    */
    struct World {
      typedef std::shared_ptr<World> SP;
      
      struct DD {
        int                  numQuadLights = 0;
        const QuadLight::DD *quadLights    = nullptr;
        int                  numDirLights  = 0;
        const DirLight::DD  *dirLights     = nullptr;
        int                  numPointLights  = 0;
        const PointLight::DD  *pointLights     = nullptr;
        int                 *instIDToUserInstID = 0;
        const affine3f      *motionDeltas       = nullptr;
        int                  numMotionDeltas    = 0;

        const DeviceMaterial *materials;
        const Sampler::DD    *samplers;
        const rtc::float4    *instanceAttributes[5];
        EnvMapLight::DD       envMapLight;
        // uint32_t              rngSeed;
        uint32_t              rank;

        /*! a "gobo" on the directional lights (experimental, set with
          the environment variables BARNEY_SUN_GOBO*, see
          World::loadSunGobo): a single-channel image which
          multiplies the light of the directional lights at a point
          P, looked up at u = dot(P - sunGoboOrigin, sunGoboU), v =
          dot(P - sunGoboOrigin, sunGoboV) (a parallel projection;
          outside [0,1]^2: 1). Row 0 of the image is v = 0. The
          cloud map of the sun of the Moana Island Scene is one. */
        const float          *sunGobo = nullptr;
        vec2i                 sunGoboDims = vec2i(0);
        vec3f                 sunGoboOrigin = vec3f(0.f);
        vec3f                 sunGoboU = vec3f(0.f);
        vec3f                 sunGoboV = vec3f(0.f);
      };
      struct {
        EnvMapLight::SP light;
        affine3f        xfm;
      } envMapLight;

      World(LDGContext *ldgContext);
      virtual ~World();

      void set(const std::vector<QuadLight::DD> &quadLights);
      void set(const std::vector<DirLight::DD> &dirLights);
      void set(const std::vector<PointLight::DD> &pointLights);
      void set(EnvMapLight::SP envMapLight, const affine3f &xfm);
      void setMotionDeltas(const std::vector<affine3f> &deltas);
      /*! reads the gobo of the directional lights from the
        environment (BARNEY_SUN_GOBO: a file of float32 values, w*h,
        rows of v; BARNEY_SUN_GOBO_DIMS: "w h"; BARNEY_SUN_GOBO_XFM:
        "ox oy oz ux uy uz vx vy vz", the corner of uv (0,0) and the
        edges to u = 1 and v = 1, in world space) */
      void loadSunGobo();

      PODData::SP instanceAttributes[5];
      PODData::SP instanceUserIDs;
      
      DD getDD(Device *device);

      struct PLD {
        QuadLight::DD *quadLights = 0;
        int numQuadLights = 0;
        DirLight::DD *dirLights = 0;
        int numDirLights = 0;
        PointLight::DD *pointLights = 0;
        int numPointLights = 0;
        affine3f *motionDeltas = 0;
        int numMotionDeltas = 0;
        float *sunGobo = 0;
      };
      vec2i sunGoboDims = vec2i(0);
      vec3f sunGoboOrigin = vec3f(0.f);
      vec3f sunGoboU = vec3f(0.f);
      vec3f sunGoboV = vec3f(0.f);
      PLD *getPLD(Device *device);
      
      std::vector<PLD> perLogical;
      DevGroup::SP const devices;
      LDGContext *const ldgContext;
    };

  }
}
