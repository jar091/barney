// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "World.h"
// std
#include <algorithm>
#include <map>

namespace BARNEY_NS {
  namespace anari {
    
    World::World(BarneyGlobalState *s)
      : Object(ANARI_WORLD, s),
        m_zeroSurfaceData(this),
        m_zeroVolumeData(this),
        m_zeroLightData(this),
        m_instanceData(this)
    {
      m_zeroGroup = new Group(s);
      m_zeroInstance = new Instance(s);
      m_zeroInstance->setParamDirect("group", m_zeroGroup.ptr);
      m_zeroInstance->commitParameters();
      m_zeroInstance->finalize();

      // never any public ref to these objects
      m_zeroGroup->refDec(helium::RefType::PUBLIC);
      m_zeroInstance->refDec(helium::RefType::PUBLIC);

      int uniqueModelID = deviceState()->nextUniqueModelID++;
      tetheredModel = deviceState()->tether->getOrCreateTetheredModel(uniqueModelID);
    }

    World::~World()
    {
      BANARI_TRACK_LEAKS(std::cout << "#banari: ~World deconstructing"
                         << std::endl);

      auto context = deviceState()->tether->context;
      for (int i = 0; i < Instance::Attributes::count; i++) {
        if (m_attributesData[i]) {
          bnRelease(m_attributesData[i]);
          m_attributesData[i] = 0;
        }
      }

      tetheredModel = {};
    }

    bool World::getProperty(const std::string_view &name,
                            ANARIDataType type,
                            void *ptr,
                            uint64_t size,
                            uint32_t flags)
    {
      if (name == "bounds" && type == ANARI_FLOAT32_BOX3) {
        if (flags & ANARI_WAIT) {
          deviceState()->commitBuffer.flush();
          makeCurrent();
        }
        box3 bounds;
        bounds.invalidate();
        std::for_each(m_instances.begin(), m_instances.end(), [&](auto *inst) {
          bounds.insert(inst->bounds());
        });
        std::memcpy(ptr, &bounds, sizeof(bounds));
        return true;
      }

      // builds the model of this device's slot now, as the next
      // render would, so that the application (anari-chop-suey) can
      // build the slots of tethered devices at the same time, by a
      // thread each, before it renders them one after the other
      if (name == "barney.buildModel" && type == ANARI_BOOL) {
        deviceState()->commitBuffer.flush();
        makeCurrent();
        const uint8_t built = 1;
        std::memcpy(ptr, &built, sizeof(built));
        return true;
      }

      return Object::getProperty(name, type, ptr, size, flags);
    }

    void World::commitParameters()
    {
      m_zeroSurfaceData = getParamObject<ObjectArray>("surface");
      m_zeroVolumeData = getParamObject<ObjectArray>("volume");
      m_zeroLightData = getParamObject<ObjectArray>("light");
      m_instanceData = getParamObject<ObjectArray>("instance");
    }

    void World::finalize()
    {
      const bool addZeroInstance =
        m_zeroSurfaceData || m_zeroVolumeData || m_zeroLightData;
      if (addZeroInstance)
        reportMessage(ANARI_SEVERITY_DEBUG, "barney::World will add zero instance");

      if (m_zeroSurfaceData) {
        reportMessage(ANARI_SEVERITY_DEBUG,
                      "barney::World found %zu surfaces in zero instance",
                      m_zeroSurfaceData->size());
        m_zeroGroup->setParamDirect("surface", getParamDirect("surface"));
      } else {
        m_zeroGroup->removeParam("surface");
      }

      if (m_zeroVolumeData) {
        reportMessage(ANARI_SEVERITY_DEBUG,
                      "barney::World found %zu volumes in zero instance",
                      m_zeroVolumeData->size());
        m_zeroGroup->setParamDirect("volume", getParamDirect("volume"));
      } else
        m_zeroGroup->removeParam("volume");

      if (m_zeroLightData) {
        reportMessage(ANARI_SEVERITY_DEBUG,
                      "barney::World found %zu lights in zero instance",
                      m_zeroLightData->size());
        m_zeroGroup->setParamDirect("light", getParamDirect("light"));
      } else
        m_zeroGroup->removeParam("light");

      m_zeroInstance->setParam("id", getParam<uint32_t>("id", ~0u));

      m_zeroGroup->commitParameters();
      m_zeroGroup->finalize();

      m_instances.clear();

      if (m_instanceData) {
        std::for_each(m_instanceData->handlesBegin(),
                      m_instanceData->handlesEnd(),
                      [&](auto *o) {
                        if (o && o->isValid())
                          m_instances.push_back((Instance *)o);
                      });
      }

      if (addZeroInstance)
        m_instances.push_back(m_zeroInstance.ptr);
    }

    void World::markFinalized()
    {
      deviceState()->markSceneChanged();
      Object::markFinalized();
    }


    BNModel World::makeCurrent()
    {
      buildBarneyModel();
      return tetheredModel->model;
    }

    void World::uploadInstanceAttributes(const InstanceAttributes &attributes)
    {
      auto barneyModel = tetheredModel->model;
      int  slot    = deviceState()->slot;
      auto context = deviceState()->tether->context;

      for (int i = 0; i < Instance::Attributes::count; i++) {
        if (m_attributesData[i]) {
          bnRelease(m_attributesData[i]);
          m_attributesData[i] = 0;
        }
        m_attributesData[i] =
          bnDataCreate(context, slot, BN_FLOAT4,
                       attributes[i].size(), attributes[i].data());
      }

      for (int i = 0; i < Instance::Attributes::count; i++) {
        std::string attribName = std::string("attribute") + std::to_string(i);
        bnSetInstanceAttributes(barneyModel, slot,
                                attribName.c_str(), m_attributesData[i]);
      }
    }

    void World::buildBarneyModel()
    {
      auto *state = deviceState();
      if (state->objectUpdates.lastSceneChange <= m_lastBarneyModelBuild)
        return;

      bool structural =
#if 1
        // iw, 4/29/26 - the logic below is broken: if only the
        // world::surface[] array changes, but neither of the groups or
        // instaneces therein was changed, then the scnee is nor marked
        // as structurally changed (because it's the group or instance
        // commits that trigger that), but of course a different surface
        // list _is_ a structural change. for now, let's not try to be
        // clever and simply rebuild all.
        true
#else
        m_lastBarneyModelBuild == 0
        || state->objectUpdates.lastStructuralChange > m_lastBarneyModelBuild
#endif
        ;

      if (structural) {
        reportMessage(ANARI_SEVERITY_DEBUG, "barney::World full model rebuild");
        fullRebuild();
      } else {
        reportMessage(ANARI_SEVERITY_DEBUG, "barney::World transform-only update");
        transformOnlyUpdate();
      }

      m_lastBarneyModelBuild = helium::newTimeStamp();
    }

    size_t World::countTransforms() const
    {
      size_t count = 0;
      for (auto inst : m_instances)
        if (inst && inst->group())
          count += inst->numTransforms();
      return count;
    }

    void World::appendAttributes(InstanceAttributes &attributes,
                                 const Instance *inst,
                                 size_t numTransforms)
    {
      // the attributes of an instance apply to all of its transforms,
      // the last 'inst->numTransforms()' ones of 'numTransforms'
      if (!inst->attributes)
        return;
      const size_t begin = numTransforms - inst->numTransforms();
      for (int i = 0; i < Instance::Attributes::count; i++) {
        if (isnan(inst->attributes->values[i].x))
          continue;
        if (attributes[i].size() < begin)
          attributes[i].resize(begin, math::float4(NAN));
        attributes[i].resize(numTransforms, inst->attributes->values[i]);
      }
    }

    void World::fullRebuild()
    {
      auto barneyModel = tetheredModel->model;
      int  slot    = deviceState()->slot;

      std::vector<BNGroup>     barneyGroups;
      std::vector<BNTransform> barneyTransforms;
      InstanceAttributes attributes;
      // one barney instance per transform (KHR_INSTANCE_TRANSFORM_ARRAY)
      const size_t numTransforms = countTransforms();
      barneyGroups.reserve(numTransforms);
      barneyTransforms.reserve(numTransforms);

      std::map<const Group *, BNGroup> groupDedup;

      for (auto inst : m_instances) {
        if (!inst) continue;
        const Group *ag = inst->group();
        if (!ag) continue;

        auto [it, inserted] = groupDedup.try_emplace(ag, nullptr);
        if (inserted)
          it->second = ag->makeBarneyGroup();
        BNGroup bg = it->second;
        if (!bg)
          continue;

        const size_t count = inst->numTransforms();
        for (size_t k = 0; k < count; k++) {
          BNTransform bt;
          inst->writeTransform(&bt, k);
          barneyTransforms.push_back(bt);
          barneyGroups.push_back(bg);
        }
        appendAttributes(attributes, inst, barneyTransforms.size());
      }

      assert(barneyModel);
      bnSetInstances(barneyModel, slot,
                     barneyGroups.data(), barneyTransforms.data(),
                     (int)barneyGroups.size());

      for (auto &[_, bg] : groupDedup)
        bnRelease(bg);

      uploadInstanceAttributes(attributes);
      uploadMotionDeltas();
      bnBuild(barneyModel, slot);
    }

    void World::transformOnlyUpdate()
    {
      auto barneyModel = tetheredModel->model;
      int  slot    = deviceState()->slot;

      std::vector<BNTransform> barneyTransforms;
      InstanceAttributes attributes;
      barneyTransforms.reserve(countTransforms());
      for (auto &a : attributes)
        a.clear();

      for (auto inst : m_instances) {
        if (!inst) continue;
        if (!inst->group()) continue;

        const size_t count = inst->numTransforms();
        for (size_t k = 0; k < count; k++) {
          BNTransform bt;
          inst->writeTransform(&bt, k);
          barneyTransforms.push_back(bt);
        }
        appendAttributes(attributes, inst, barneyTransforms.size());
      }

      assert(barneyModel);
      uploadInstanceAttributes(attributes);
      bnUpdateInstanceTransforms(barneyModel, slot,
                                 barneyTransforms.data(),
                                 (int)barneyTransforms.size());
      uploadMotionDeltas();
    }

    void World::uploadMotionDeltas()
    {
      bool anyMotion = false;
      for (auto inst : m_instances) {
        if (inst && inst->group() && inst->hasMotionTransform()) {
          anyMotion = true;
          break;
        }
      }
      auto barneyModel = tetheredModel->model;
      int  slot        = deviceState()->slot;
      if (!anyMotion) {
        bnSetInstanceMotionDeltas(barneyModel, slot, nullptr, 0);
        return;
      }
      std::vector<BNTransform> deltas;
      deltas.reserve(countTransforms());
      for (auto inst : m_instances) {
        if (!inst || !inst->group()) continue;
        BNTransform bt;
        inst->writeMotionDelta(&bt);
        deltas.insert(deltas.end(), inst->numTransforms(), bt);
      }
      bnSetInstanceMotionDeltas(barneyModel, slot,
                                deltas.data(),
                                (int)deltas.size());
    }
    
  } // ::BARNEY_NS::anari
} // ::BARNEY_NS

BARNEY_ANARI_TYPEFOR_DEFINITION(BARNEY_NS::anari::World *);
