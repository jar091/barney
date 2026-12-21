// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "Instance.h"
#include "native/common/InstanceTransform.h"
// anari
#include <anari/anari_cpp/ext/linalg.h>

namespace BARNEY_NS {
  namespace anari {
    
    Instance::Instance(BarneyGlobalState *s)
      : Object(ANARI_INSTANCE, s), m_xfmArray(this) {}

    Instance::~Instance()
    {
      if (attributes) delete attributes;
    }

    void Instance::commitParameters()
    {
      math::mat4 xfm = anari::math::identity;
      getParam("transform", ANARI_FLOAT32_MAT4, &xfm);
      // KHR_INSTANCE_TRANSFORM_ARRAY ('id' arrays are not read: barney
      // numbers the instances for the instance ID channel)
      m_xfmArray = getParamObject<Array1D>("transform");

      math::mat4 prevXfm = xfm;
      m_hasPrevTransform = getParam("motion.transform",
                                    ANARI_FLOAT32_MAT4, &prevXfm);
      
      Attributes attributes;
      for (int i=0;i<attributes.count;i++)
        attributes.values[i] = math::float4(NAN);
      assert(attributes.count == 5);
      getParam("attribute0",ANARI_FLOAT32_VEC4, (void *)&attributes.values[0]);
      getParam("attribute1",ANARI_FLOAT32_VEC4, (void *)&attributes.values[1]);
      getParam("attribute2",ANARI_FLOAT32_VEC4, (void *)&attributes.values[2]);
      getParam("attribute3",ANARI_FLOAT32_VEC4, (void *)&attributes.values[3]);
      getParam("color",     ANARI_FLOAT32_VEC4, (void *)&attributes.values[4]);
      m_id = getParam("id",~0);
    
      if (isnan(attributes.values[0].x) &&
          isnan(attributes.values[1].x) &&
          isnan(attributes.values[2].x) &&
          isnan(attributes.values[3].x) &&
          isnan(attributes.values[4].x)) {
        // no attributes worth storing ....
        if (this->attributes) {
          delete this->attributes;
          this->attributes = 0;
        }
      } else {
        // we *do* have to store attributes      
        if (!this->attributes) this->attributes = new Attributes;
        *this->attributes = attributes;
      }
    
      m_transform     = xfm;
      m_prevTransform = prevXfm;
      m_previousTransformValid = m_transformValid;
      const owl::common::affine3f nativeXfm(
        owl::common::LinearSpace3f(
          owl::common::vec3f(xfm[0].x, xfm[0].y, xfm[0].z),
          owl::common::vec3f(xfm[1].x, xfm[1].y, xfm[1].z),
          owl::common::vec3f(xfm[2].x, xfm[2].y, xfm[2].z)),
        owl::common::vec3f(xfm[3].x, xfm[3].y, xfm[3].z));
      m_transformValid = native::usableInstanceTransform(nativeXfm);
      m_previousGroup = m_group.ptr;
      m_group = getParamObject<Group>("group");
    }

    void Instance::finalize()
    {
      if (m_xfmArray && m_xfmArray->elementType() != ANARI_FLOAT32_MAT4) {
        reportMessage(ANARI_SEVERITY_WARNING,
                      "'transform' array elements are %s, but need to be %s",
                      anari::toString(m_xfmArray->elementType()),
                      anari::toString(ANARI_FLOAT32_MAT4));
        m_xfmArray = {};
      }
      if (!m_group)
        reportMessage(ANARI_SEVERITY_WARNING, "missing 'group' on ANARIInstance");
      if (!m_transformValid)
        reportMessage(ANARI_SEVERITY_WARNING,
                      "omitting ANARIInstance: transform requires a finite inverse");
    }

    void Instance::markFinalized()
    {
      if (m_group.ptr != m_previousGroup
          || m_transformValid != m_previousTransformValid)
        deviceState()->markStructuralSceneChanged();
      else
        deviceState()->markSceneChanged();
      Object::markFinalized();
    }

    bool Instance::isValid() const
    {
      return m_group && m_transformValid;
    }

    const Group *Instance::group() const
    {
      return m_group.ptr;
    }

    size_t Instance::numTransforms() const
    {
      return m_xfmArray ? m_xfmArray->size() : size_t(1);
    }

    void Instance::writeTransform(BNTransform *out, size_t i) const
    {
      const math::mat4 &xfm
        = m_xfmArray ? ((const math::mat4 *)m_xfmArray->begin())[i] : m_transform;
      out->l.vx = (const bn_float3&)xfm[0];
      out->l.vy = (const bn_float3&)xfm[1];
      out->l.vz = (const bn_float3&)xfm[2];
      out->p    = (const bn_float3&)xfm[3];
    };
  
    void Instance::writeMotionDelta(BNTransform *out) const
    {
      const math::mat4 delta = hasMotionTransform()
        ? math::mul(m_prevTransform, math::inverse(m_transform))
        : math::mat4(anari::math::identity);
      out->l.vx = (const bn_float3&)delta[0];
      out->l.vy = (const bn_float3&)delta[1];
      out->l.vz = (const bn_float3&)delta[2];
      out->p    = (const bn_float3&)delta[3];
    }
  
    box3 Instance::bounds() const
    {
      const box3 local = group()->bounds();

      box3 result;
      result.invalidate();

      // a group without surfaces and volumes (one of lights only) has
      // no bounds: transforming its inverted, infinite box gives
      // infinities and NaNs, which then end up in the bounds of the
      // whole world
      if (local.empty())
        return result;

      const size_t count = numTransforms();
      for (size_t k = 0; k < count; k++) {
        const math::mat4 &xfm
          = m_xfmArray ? ((const math::mat4 *)m_xfmArray->begin())[k] : m_transform;
        // the box of all eight transformed corners: two of them do not
        // bound the box once the transform rotates
        for (int i = 0; i < 8; i++) {
          const math::float4 corner((i & 1) ? local.upper.x : local.lower.x,
                                    (i & 2) ? local.upper.y : local.lower.y,
                                    (i & 4) ? local.upper.z : local.lower.z,
                                    1.f);
          const math::float4 p = mul(xfm, corner);
          result.insert(math::float3(p.x, p.y, p.z));
        }
      }

      return result;
    }

  }
}

BARNEY_ANARI_TYPEFOR_DEFINITION(BARNEY_NS::anari::Instance *);
