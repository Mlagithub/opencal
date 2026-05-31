#ifndef OPENCAL_STUDIO_ISTUDIOMODEL_HPP
#define OPENCAL_STUDIO_ISTUDIOMODEL_HPP

#include "IModelDescriptor.hpp"
#include "RenderBuffer.hpp"
#include <vector>

namespace OpenCAL_Studio {

class IStudioModel : public IModelDescriptor {
public:
    virtual ~IStudioModel() = default;

    // Initialize the model
    virtual void init() = 0;

    // Reset the model (inherited from IModelDescriptor)
    // virtual void resetModel() = 0;

    // Perform one step of the simulation
    virtual void step() = 0;

    // Push the current state to the render buffer
    virtual void pushRenderData(RenderBuffer& buffer) = 0;

    // Optional ImGui render hook for native vector rendering over the viewport
    virtual void drawOverlay(struct ImDrawList* /*draw_list*/, struct ImVec2 /*p_min*/, struct ImVec2 /*p_max*/) {}

    // Optional ImGui render hook for model-specific analysis panels
    virtual void onImGuiRender(class SimulationController* /*ctrl*/) {}

    // Optional hook for model to handle its own camera panning/zooming.
    // Return true if handled (so the UI camera doesn't double-apply it).
    virtual bool handleCameraInput(float /*dx*/, float /*dy*/, float /*zoom_factor*/) {
        return false;
    }
};

} // namespace OpenCAL_Studio

#endif // OPENCAL_STUDIO_ISTUDIOMODEL_HPP
