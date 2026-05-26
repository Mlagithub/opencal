#ifndef OPENCAL_STUDIO_RENDER_BUFFER_HPP
#define OPENCAL_STUDIO_RENDER_BUFFER_HPP

#include <vector>
#include <mutex>

namespace OpenCAL_Studio {

/**
 * @brief Thread-safe double buffering structure to pass pixel data
 *        from the background CA compute engine to the ImGui frontend.
 */
class RenderBuffer {
public:
    RenderBuffer() : width(0), height(0), dirty(false) {}

    // Called by compute thread: copy raw substate to pixels
    void write(const std::vector<float>& new_data, int w, int h) {
        std::lock_guard<std::mutex> lock(mutex);
        data = new_data;
        width = w;
        height = h;
        dirty = true;
    }

    // Called by UI thread: copy pixels for GL texture update
    bool read(std::vector<float>& out_data, int& out_w, int& out_h) {
        std::lock_guard<std::mutex> lock(mutex);
        if (dirty) {
            out_data = data;
            out_w = width;
            out_h = height;
            dirty = false;
            return true;
        }
        return false;
    }

private:
    std::vector<float> data;
    int width;
    int height;
    bool dirty;
    std::mutex mutex;
};

} // namespace OpenCAL_Studio

#endif // OPENCAL_STUDIO_RENDER_BUFFER_HPP
