#ifndef OPENCAL_STUDIO_VIEWPORT_CAMERA_HPP
#define OPENCAL_STUDIO_VIEWPORT_CAMERA_HPP

#include "imgui.h"
#include "IStudioModel.hpp"

namespace OpenCAL_Studio {

class ViewportCamera {
public:
    ViewportCamera() : zoom(1.0f), offset(0.0f, 0.0f), auto_fit(true) {}

    void processInput(const ImVec2& viewport_pos, const ImVec2& viewport_size, const ImVec2& image_size, IStudioModel* active_model) {
        ImGuiIO& io = ImGui::GetIO();
        
        bool model_handled = false;
        
        if (ImGui::IsWindowHovered()) {
            float dx = 0.0f;
            float dy = 0.0f;
            float z_factor = 1.0f;

            if (io.MouseWheel != 0.0f) {
                z_factor = (io.MouseWheel > 0) ? 1.1f : (1.0f / 1.1f);
            }
            if (ImGui::IsMouseDragging(ImGuiMouseButton_Middle) || 
                ImGui::IsMouseDragging(ImGuiMouseButton_Right) || 
                ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
                dx = io.MouseDelta.x;
                dy = io.MouseDelta.y;
            }

            if (active_model && (z_factor != 1.0f || dx != 0.0f || dy != 0.0f)) {
                float rel_dx = dx / viewport_size.x;
                float rel_dy = dy / viewport_size.y;
                model_handled = active_model->handleCameraInput(rel_dx, rel_dy, z_factor);
            }
            
            if (model_handled) {
                auto_fit = true; // Ensure UI camera stays in fit mode if model handles zoom/pan internally
            } else if (z_factor != 1.0f || dx != 0.0f || dy != 0.0f) {
                auto_fit = false;
            }
        }

        if (auto_fit && image_size.x > 0 && image_size.y > 0) {
            fitToViewport(viewport_size, image_size);
        }

        // Process manual pan/zoom if auto-fit is disabled
        if (!auto_fit && !model_handled && ImGui::IsWindowHovered()) {
            // Zoom
            if (io.MouseWheel != 0.0f) {
                float zoom_factor = 1.1f;
                ImVec2 mouse_pos = io.MousePos;
                ImVec2 mouse_rel = ImVec2(mouse_pos.x - viewport_pos.x - offset.x, 
                                          mouse_pos.y - viewport_pos.y - offset.y);
                
                float old_zoom = zoom;
                if (io.MouseWheel > 0) {
                    zoom *= zoom_factor;
                } else {
                    zoom /= zoom_factor;
                }
                
                // Adjust offset to zoom towards mouse cursor
                float zoom_ratio = zoom / old_zoom;
                offset.x -= mouse_rel.x * (zoom_ratio - 1.0f);
                offset.y -= mouse_rel.y * (zoom_ratio - 1.0f);
            }
            
            // Pan
            if (ImGui::IsMouseDragging(ImGuiMouseButton_Middle) || 
                ImGui::IsMouseDragging(ImGuiMouseButton_Right) || 
                ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
                ImVec2 delta = io.MouseDelta;
                offset.x += delta.x;
                offset.y += delta.y;
            }
        }
    }

    // Get the drawing parameters for ImGui::Image
    void getRenderParams(const ImVec2& image_size, ImVec2& out_p_min, ImVec2& out_p_max) const {
        ImVec2 p_min = ImGui::GetCursorScreenPos();
        p_min.x += offset.x;
        p_min.y += offset.y;
        
        ImVec2 p_max = ImVec2(p_min.x + image_size.x * zoom, p_min.y + image_size.y * zoom);
        
        out_p_min = p_min;
        out_p_max = p_max;
    }

    void fitToViewport(const ImVec2& viewport_size, const ImVec2& image_size) {
        if (image_size.x == 0 || image_size.y == 0) return;
        
        float zoom_x = viewport_size.x / image_size.x;
        float zoom_y = viewport_size.y / image_size.y;
        zoom = std::min(zoom_x, zoom_y); // Match perfectly without margin
        
        float scaled_w = image_size.x * zoom;
        float scaled_h = image_size.y * zoom;
        offset.x = (viewport_size.x - scaled_w) * 0.5f;
        offset.y = (viewport_size.y - scaled_h) * 0.5f;
    }

    void reset() {
        auto_fit = true;
    }

private:
    float zoom;
    ImVec2 offset;
    bool auto_fit;
};

} // namespace OpenCAL_Studio

#endif // OPENCAL_STUDIO_VIEWPORT_CAMERA_HPP
