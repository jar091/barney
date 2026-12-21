// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/light/EnvMap.h"
#include "native/light/DirLight.h"
#include "native/light/PointLight.h"
#include "native/light/SpotLight.h"
#include "native/light/QuadLight.h"

namespace BARNEY_NS {
  namespace native {
    
    struct DeviceWorld {
      int                  numQuadLights = 0;
      const QuadLight::DD *quadLights    = nullptr;
      int                  numDirLights  = 0;
      const DirLight::DD  *dirLights     = nullptr;
      int                  numPointLights  = 0;
      const PointLight::DD  *pointLights     = nullptr;
      /*! spot and ring lights */
      int                  numSpotLights = 0;
      const SpotLight::DD *spotLights    = nullptr;
      int                 *instIDToUserInstID = 0;
      // Indexed by native input instance ID, like instance attributes.
      const float         *instanceOrientations = nullptr;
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
    
  }
}
