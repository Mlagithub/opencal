#ifndef OPENCAL_STUDIO_GRID2D_RENDERER_HPP
#define OPENCAL_STUDIO_GRID2D_RENDERER_HPP

#include <GLFW/glfw3.h>
#include "RenderBuffer.hpp"
#include "ColorPalette.hpp"
#include <iostream>
#include <vector>

#ifndef GL_CLAMP_TO_EDGE
#define GL_CLAMP_TO_EDGE 0x812F
#endif

namespace OpenCAL_Studio {

class Grid2DRenderer {
public:
    Grid2DRenderer() : texture_id(0), width(0), height(0) {
        glGenTextures(1, &texture_id);
        glBindTexture(GL_TEXTURE_2D, texture_id);

        // Setup filtering parameters for display
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        
        glBindTexture(GL_TEXTURE_2D, 0);
    }

    ~Grid2DRenderer() {
        if (texture_id) {
            glDeleteTextures(1, &texture_id);
        }
    }

    // Called on the main UI thread to pull data from RenderBuffer
    void update(RenderBuffer& buffer, const ColorPalette& palette) {
        std::vector<float> float_data;
        int w, h;
        
        if (buffer.read(float_data, w, h)) {
            // Apply color mapping
            std::vector<uint8_t> pixels(w * h * 4);
            for (size_t i = 0; i < float_data.size(); ++i) {
                RGBA color = palette.map(float_data[i]);
                pixels[i * 4]     = color.r;
                pixels[i * 4 + 1] = color.g;
                pixels[i * 4 + 2] = color.b;
                pixels[i * 4 + 3] = color.a;
            }

            glBindTexture(GL_TEXTURE_2D, texture_id);
            
            // If size changed, reallocate memory
            if (w != width || h != height) {
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
                width = w;
                height = h;
            } else {
                // Fast update
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
            }
            
            glBindTexture(GL_TEXTURE_2D, 0);
            current_pixels = std::move(pixels);
        }
    }

    const std::vector<uint8_t>& getPixels() const { return current_pixels; }

    GLuint getTextureID() const {
        return texture_id;
    }
    
    int getWidth() const { return width; }
    int getHeight() const { return height; }

private:
    GLuint texture_id;
    int width;
    int height;
    std::vector<uint8_t> current_pixels;
};

} // namespace OpenCAL_Studio

#endif // OPENCAL_STUDIO_GRID2D_RENDERER_HPP
