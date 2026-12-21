// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <bit>
#include "native/render/Ray.h"
#include "native/render/Renderer.h"
#include "native/render/World.h"

namespace BARNEY_NS {
namespace native {
constexpr int MAX_PATH_DEPTH = 10;
constexpr int MAX_DIFFUSE_BOUNCES = 1;

#if RTC_DEVICE_CODE

inline __rtc_device float safe_eps(float f, vec3f v)
{
  return max(f, 1e-6f * reduce_max(abs(v)));
}

// A diffuse proposal past the diffuse bounce budget is discarded, so its
// density is not part of the continuation estimator.
inline __rtc_device float continuationPdf(
    float pdf, float diffusePdf, bool isDiffuseBudgetSpent)
{
  return isDiffuseBudgetSpent ? max(pdf - diffusePdf, 0.f) : pdf;
}

inline __rtc_device bool hasEnvironment(
    const World::DD &w, const Renderer::DD &r)
{
  return w.envMapLight.texture || r.ambientRadiance > 0.f;
}

inline __rtc_device int lightCount(const World::DD &w, const Renderer::DD &r)
{
  return w.numQuadLights + w.numDirLights + w.numPointLights
      + w.numSpotLights
      + int(hasEnvironment(w, r));
}

inline __rtc_device float environmentProbability(
    const World::DD &w, const Renderer::DD &r, vec3f dir)
{
  if (!hasEnvironment(w, r))
    return 0.f;
  return (w.envMapLight.texture ? w.envMapLight.pdf(dir) : ONE_OVER_FOUR_PI)
      / float(lightCount(w, r));
}

/*! the gobo of the directional lights at P (World::DD::sunGobo),
  bilinear; 1 without one or outside it */
inline __rtc_device
float sunGoboAt(const World::DD &world, const vec3f P)
{
  if (!world.sunGobo)
    return 1.f;
  const vec3f d = P - world.sunGoboOrigin;
  const float u = dot(d, world.sunGoboU);
  const float v = dot(d, world.sunGoboV);
  if (!(u >= 0.f && u <= 1.f && v >= 0.f && v <= 1.f))
    return 1.f;
  const int w = world.sunGoboDims.x, h = world.sunGoboDims.y;
  const float x = fminf(fmaxf(u * w - .5f, 0.f), float(w - 1));
  const float y = fminf(fmaxf(v * h - .5f, 0.f), float(h - 1));
  const int x0 = int(x), y0 = int(y);
  const int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
  const float fx = x - x0, fy = y - y0;
  const float *g = world.sunGobo;
  const float a = g[size_t(y0) * w + x0] * (1.f - fx) + g[size_t(y0) * w + x1] * fx;
  const float b = g[size_t(y1) * w + x0] * (1.f - fx) + g[size_t(y1) * w + x1] * fx;
  return a * (1.f - fy) + b * fy;
}

inline __rtc_device bool sampleLights(Light::Sample &s,
    const World::DD &w,
    const Renderer::DD &r,
    vec3f P,
    Random &random)
{
  const int count = lightCount(w, r);
  if (!count)
    return false;
  int index = min(int(random() * count), count - 1);
  s = {};
  s.selectionProbability = 1.f / float(count);
  if (index < w.numQuadLights) {
    const auto &light = w.quadLights[index];
    const vec3f delta =
        light.corner + random() * light.edge0 + random() * light.edge1 - P;
    const float d2 = dot(delta, delta);
    if (!(d2 > 0.f) || !(light.area > 0.f))
      return false;
    s.distance = sqrtf(d2);
    s.direction = delta / s.distance;
    const float cosine = -dot(light.normal, s.direction);
    if (!(cosine > 0.f))
      return false;
    s.radiance = light.emission;
    s.pdf = d2 / (light.area * cosine);
  } else if ((index -= w.numQuadLights) < w.numDirLights) {
    const auto &light = w.dirLights[index];
    s.direction = -light.direction;
    s.distance = BARNEY_INF;
    s.radiance = light.color * light.radiance * sunGoboAt(w, P);
    s.delta = true;
  } else if ((index -= w.numDirLights) < w.numPointLights) {
    const auto &light = w.pointLights[index];
    const vec3f delta = light.position - P;
    const float d2 = dot(delta, delta);
    if (!(d2 > 0.f))
      return false;
    s.distance = sqrtf(d2);
    s.direction = delta / s.distance;
    s.radiance = light.radianceTowards(P) / d2;
    s.delta = true;
  } else if ((index -= w.numPointLights) < w.numSpotLights) {
    // spot light, or ring light (a spot light with a Lambertian disk or
    // annulus as emitter)
    const auto &light = w.spotLights[index];
    vec3f lightP = light.position;
    if (light.area > 0.f) {
      // uniform sample on the (transformed) ring
      const float rho = sqrtf(
          light.innerFrac2 + random() * (1.f - light.innerFrac2));
      const float phi = TWO_PI * random();
      lightP = lightP + (rho * cosf(phi)) * light.du
          + (rho * sinf(phi)) * light.dv;
    }
    const vec3f delta = lightP - P;
    const float d2 = dot(delta, delta);
    if (!(d2 > 0.f))
      return false;
    s.distance = sqrtf(d2);
    s.direction = delta / s.distance;
    const float cosine = -dot(light.axis, s.direction);
    float profile = light.coneWeight(cosine);
    if (light.lambertian)
      profile *= fmaxf(cosine, 0.f);
    if (!(profile > 0.f))
      return false;
    if (light.area > 0.f) {
      // the ring's radiance is that along its axis; the Lambertian
      // cosine is part of the area-to-solid-angle conversion
      s.radiance = light.color * (light.emission * light.coneWeight(cosine));
      s.pdf = d2 / (light.area * cosine);
    } else {
      s.radiance = light.color * (light.emission * profile / d2);
      s.delta = true;
    }
  } else {
    if (w.envMapLight.texture) {
      s = w.envMapLight.sample(random);
      s.selectionProbability = 1.f / float(count);
    } else {
      s.direction = randomDirection(random);
      s.distance = BARNEY_INF;
      s.radiance = vec3f(r.ambientRadiance);
      s.pdf = ONE_OVER_FOUR_PI;
    }
    s.environment = true;
  }
  return s.delta || (s.pdf > 0.f && isfinite(s.pdf));
}

inline __rtc_device vec3f radianceFromEnv(
    const World::DD &w, const Renderer::DD &r, const Ray &ray)
{
  const auto &env = w.envMapLight;
  if (!env.texture)
    return vec3f(r.ambientRadiance);
  const vec3f d = normalize(xfmVector(env.toLocal, normalize((vec3f)ray.dir)));
  const vec4f c = rtc::tex2D<vec4f>(env.texture,
      sphericalPhi(d) * ONE_OVER_TWO_PI,
      sphericalTheta(d) * ONE_OVER_PI);
  return env.scale * vec3f(c.x, c.y, c.z);
}

inline __rtc_device void bounce(const World::DD &world,
    const Renderer::DD &renderer,
    vec3f &fragment,
    Ray &ray,
    PathState &state,
    Ray &shadowRay,
    PathState &shadowState,
/* primary rays have generation 0, first bounce rays (as well as first
   shadow ray) are generation 1, etc */ 
    int generation)
{
  const bool missed = !ray.hadHit();
  if (ray.isShadowRay) {
    if (missed)
      // P: the transmittance of the refracting surfaces it went through
      // (see Ray::passTransmissive)
      fragment = (vec3f)state.throughput * (float)state.misWeight * ray.P;
    ray.markAsInvalid();
    return;
  }
  if (ray.isInMedium) {
    // absorption on the way through the volume behind a refracting
    // surface (see PathState::mediumSigma); a ray which leaves it
    // without hitting anything is absorbed completely
    const vec3f sigma = state.mediumSigma;
    if (reduce_max(sigma) > 0.f) {
      const float dist =
          missed ? BARNEY_INF : ray.tMax * length((vec3f)ray.dir);
      state.throughput = (vec3f)state.throughput
          * vec3f(sigma.x > 0.f ? expf(-sigma.x * dist) : 1.f,
              sigma.y > 0.f ? expf(-sigma.y * dist) : 1.f,
              sigma.z > 0.f ? expf(-sigma.z * dist) : 1.f);
    }
  }
  if (missed) {
    // Only primary rays ever see the background, and an explicitly
    // specified one takes precedence over the env map.
    fragment
      = (generation == 0)
      ? (world.envMapLight.texture && world.envMapLight.visible
         && !renderer.bgSpecified
         ? radianceFromEnv(world, renderer, ray)
         : state.miss.color)
      : state.throughput * radianceFromEnv(world, renderer, ray)
      * (float)state.misWeight;
    ray.markAsInvalid();
    return;
  }
  const vec3f geometricNormal = ray.getGeometricNormal();
  const bool volume = geometricNormal == vec3f(0.f);
  const vec3f V = -normalize((vec3f)ray.dir);
  const bool front = dot(geometricNormal, V) > 0.f;
  const vec3f orientedGeometricNormal = front ? geometricNormal : -geometricNormal;
  const PackedBSDF bsdf = ray.getBSDF();
  const vec3f incoming = state.throughput;
  fragment += incoming * bsdf.getEmission();
  if (state.emissionOnly) {
    // this ray exceeded one of the renderer's path length limits: it was
    // only traced to find emitted light (above) or the environment
    // (handled with the misses).
    ray.markAsInvalid();
    return;
  }
  ShadingInteraction interaction;
  interaction.P = ray.P;
  interaction.geometricNormal = orientedGeometricNormal;
  interaction.shadingNormal = ray.getShadingNormal();
  interaction.wo = V;
  interaction.insideMedium = ray.isInMedium;
  const float epsilon = safe_eps(1e-4f, interaction.P);
  Random random(ray.rngSeed, std::bit_cast<uint32_t>(ray.tMax));
  // The renderer's 'maxBounce' and 'maxDiffuseBounce' replace the built-in
  // limits if they are set: a bounce that exceeds those is still traced, for
  // emission and environment only (see below), so it does count as an
  // estimator for the environment.
  bool canContinue = renderer.maxBounce >= 0 || generation < MAX_PATH_DEPTH;
  const bool isDiffuseBudgetSpent = renderer.maxDiffuseBounce < 0
      && state.numDiffuseBounces >= MAX_DIFFUSE_BOUNCES;
  // Degenerate surfaces also lack a normal, so only the BSDF type identifies
  // a volume collision.
  const bool isPhaseFunction = bsdf.type == PackedBSDF::TYPE_HGPhase
      || bsdf.type == PackedBSDF::TYPE_SimplePhase;
  if (isPhaseFunction) {
#if BARNEY_USE_MULTI_SCATTERING
    canContinue = canContinue && renderer.volumeMultiScatter
        && state.numVolumeBounces < renderer.maxVolumeBounces;
#else
    canContinue = false;
#endif
  }
  Light::Sample light;
  if (sampleLights(light, world, renderer, interaction.P, random)) {
    // Shadow rays to lights which paths can not hit themselves (everything
    // but the environment) go straight through refracting surfaces, with
    // their transmittance (see Triangles' anyHit): without that the bottom
    // of water is dark. The light behind a refracting surface that a path
    // got to has therefore been counted at the path's previous vertex.
    // Paths find the environment through such surfaces, so its shadow rays
    // stop there.
    const bool isBehind =
        !volume && dot(orientedGeometricNormal, light.direction) < 0.f;
    interaction.noRefraction = !light.environment && generation > 0;
    const EvalRes e = bsdf.evalProjected(interaction, light.direction);
    interaction.noRefraction = false;
    const float probability =
        light.selectionProbability * (light.delta ? 1.f : light.pdf);
    if (probability > 0.f && reduce_max(e.value) > 0.f) {
      const vec3f offset =
          volume ? V : (dot(orientedGeometricNormal, light.direction) > 0.f ? orientedGeometricNormal : -orientedGeometricNormal);
      makeShadowRay(shadowRay,
          shadowState,
          directLightContribution(incoming, e, light.radiance, probability,
              light.environment && canContinue
                  ? continuationPdf(e.pdf, e.diffusePdf, isDiffuseBudgetSpent)
                  : 0.f),
          interaction.P + epsilon * offset,
          light.direction,
          light.distance * (1.f - 2.f * epsilon));
      shadowRay.passTransmissive = !light.environment;
      shadowRay.isInMedium =
          (isBehind && bsdf.isRefracting()) ? !ray.isInMedium : ray.isInMedium;
      shadowRay.rngSeed = ray.rngSeed;
      ray.rngSeed.next(std::bit_cast<uint32_t>(ray.tMax));
      shadowRay._dbg = ray._dbg;
      shadowRay.crosshair = ray.crosshair;
      shadowState.pixelID = state.pixelID;
    }
  }
  ray.markAsInvalid();
  if (!canContinue)
    return;
  ScatterResult s;
  bsdf.scatter(s, interaction, random);
  if (!s.valid())
    return;
  const bool transmission = (s.event == ScatterResult::TRANSMISSION);
  if (!volume
      && (transmission
          ? dot(orientedGeometricNormal, s.dir) >= 0.f
          : dot(orientedGeometricNormal, s.dir) <= 0.f))
    return;
  if (s.event == ScatterResult::VOLUME_EVENT)
    state.numVolumeBounces = state.numVolumeBounces + 1;
  if (s.type == ScatterResult::DIFFUSE) {
    if (isDiffuseBudgetSpent)
      return;
    state.numDiffuseBounces = state.numDiffuseBounces + 1;
  }
  // Path length limits of the renderer, with the meaning they have in
  // cycles: 'generation' is the number of bounces before this hit, the bounce
  // we are about to do is counted in total and by its kind (diffuse; through
  // the surface; everything else is a glossy or specular reflection). A bounce
  // that exceeds a limit still gets traced, but only to collect emission and
  // environment light.
  bool exceedsLimit =
      renderer.maxBounce >= 0 && generation + 1 > renderer.maxBounce;
  if (s.type == ScatterResult::DIFFUSE) {
    if (renderer.maxDiffuseBounce >= 0
        && state.numDiffuseBounces > renderer.maxDiffuseBounce)
      exceedsLimit = true;
  } else if (transmission) {
    if (state.numTransmissionBounces < 255)
      state.numTransmissionBounces = state.numTransmissionBounces + 1;
    if (renderer.maxTransmissionBounce >= 0
        && state.numTransmissionBounces > renderer.maxTransmissionBounce)
      exceedsLimit = true;
  } else if (s.event == ScatterResult::REFLECTION) {
    if (state.numGlossyBounces < 255)
      state.numGlossyBounces = state.numGlossyBounces + 1;
    if (renderer.maxGlossyBounce >= 0
        && state.numGlossyBounces > renderer.maxGlossyBounce)
      exceedsLimit = true;
  }
  if (exceedsLimit)
    state.emissionOnly = 1;
  ray.clearHit();
  ray.tMax = BARNEY_INF;
  ray.dir = normalize(s.dir);
  ray.org = interaction.P
      + epsilon * (volume ? (vec3f)ray.dir : (transmission ? -orientedGeometricNormal : orientedGeometricNormal));
  // (diffuse transmission is thin-walled: no change of medium)
  if (transmission && s.type != ScatterResult::DIFFUSE) {
    ray.isInMedium = !ray.isInMedium;
    // the absorption of the volume the path enters
    if (ray.isInMedium)
      state.mediumSigma = bsdf.mediumSigma();
  }
  state.throughput = incoming * s.weight;
  const float lightPdf = environmentProbability(world, renderer, ray.dir);
  // Without a competing environment density the weight is irrelevant, and
  // dividing by a fully diffuse density would not be finite.
  state.misWeight = (s.delta || lightPdf == 0.f)
      ? 1.f
      : s.pdf / (continuationPdf(s.pdf, s.diffusePdf, isDiffuseBudgetSpent)
            + lightPdf);
}
#endif

} // namespace native
} // namespace BARNEY_NS
