// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "anari/Group.h"
#include "anari/Array.h"

namespace BARNEY_NS {
  namespace anari {
    
    struct Instance : public Object
    {
      struct Attributes {
        enum { count = 5 };
        // for sake of easier processing we store those as jsut five
        // unnamed attributes; at the time fo thise writing attibute[4]
        // is implicitly color (across all anari apps, not just banrey),
        // but that may of course change going forward
        math::float4 values[count];
      };
  
      Instance(BarneyGlobalState *s);
      ~Instance() override;

      void commitParameters() override;
      void finalize() override;
      void markFinalized() override;

      bool isValid() const override;

      const Group *group() const;

      /*! number of transforms: the size of the 'transform' array
        (KHR_INSTANCE_TRANSFORM_ARRAY), else 1. Each one is an instance
        of the group of its own in the barney model */
      size_t numTransforms() const;

      /*! writes the anari 4x4 matrix (the i'th one of the array of
        transforms, if there is one) out into a barney-style 4x3
        matrix, into the memory location indicated by the provided
        pointer */
      void writeTransform(BNTransform *out, size_t i = 0) const;

      /*! world-space motion delta = prev_transform * inverse(curr_transform).
        Returns identity if no motion.transform param was set (i.e. object
        is stationary). Written into the BNTransform out param in the same
        4x3 layout writeTransform() uses. */
      void writeMotionDelta(BNTransform *out) const;

      /*! true iff the app supplied a motion.transform param on this
        instance (not just left it at the default of curr==prev). An
        instance with an array of transforms has no motion */
      bool hasMotionTransform() const
      { return m_hasPrevTransform && !m_xfmArray; }

      box3 bounds() const;

      /*! attributes for that instance, if specified. if not specifies
        this will be a null pointer */
      Attributes *attributes = 0;
      int         m_id = ~0;
    private:
      math::mat4  m_transform;
      // KHR_INSTANCE_TRANSFORM_ARRAY: one instance per transform
      helium::ChangeObserverPtr<Array1D> m_xfmArray;
      math::mat4  m_prevTransform;
      bool        m_hasPrevTransform = false;
      bool        m_transformValid = true;
      bool        m_previousTransformValid = true;
      helium::IntrusivePtr<Group> m_group;
      const Group *m_previousGroup = nullptr;
    };

  }
}

BARNEY_ANARI_TYPEFOR_SPECIALIZATION(BARNEY_NS::anari::Instance *, ANARI_INSTANCE);
