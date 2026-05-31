#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"

#include <GLFW/glfw3.h> // Will drag system OpenGL headers

#include <iostream>
#include <fstream>
#include "RenderBuffer.hpp"
#include "SimulationController.hpp"
#include "Grid2DRenderer.hpp"
#include "ViewportCamera.hpp"
#include "ColorPalette.hpp"

#pragma warning(push)
#pragma warning(disable : 4334)
#pragma warning(disable : 4244)
#pragma warning(disable : 4267)
#include "gif.h"
#pragma warning(pop)

#include "models/GameOfLifeModel.hpp"
#include "models/SciddicaTModel.hpp"
#include "models/ParticleLeniaModel.hpp"

using namespace OpenCAL_Studio;

static void glfw_error_callback(int error, const char* description) {
    fprintf(stderr, "GLFW Error %d: %s\n", error, description);
}

void ApplyModernTheme(ImGuiStyle& style) {
    ImVec4* colors = style.Colors;
    colors[ImGuiCol_Text]                   = ImVec4(0.95f, 0.96f, 0.98f, 1.00f);
    colors[ImGuiCol_TextDisabled]           = ImVec4(0.50f, 0.50f, 0.50f, 1.00f);
    colors[ImGuiCol_WindowBg]               = ImVec4(0.13f, 0.14f, 0.17f, 1.00f);
    colors[ImGuiCol_ChildBg]                = ImVec4(0.13f, 0.14f, 0.17f, 1.00f);
    colors[ImGuiCol_PopupBg]                = ImVec4(0.08f, 0.08f, 0.10f, 0.94f);
    colors[ImGuiCol_Border]                 = ImVec4(0.24f, 0.25f, 0.29f, 1.00f);
    colors[ImGuiCol_BorderShadow]           = ImVec4(0.00f, 0.00f, 0.00f, 0.00f);
    colors[ImGuiCol_FrameBg]                = ImVec4(0.20f, 0.22f, 0.27f, 1.00f);
    colors[ImGuiCol_FrameBgHovered]         = ImVec4(0.28f, 0.30f, 0.36f, 1.00f);
    colors[ImGuiCol_FrameBgActive]          = ImVec4(0.35f, 0.38f, 0.45f, 1.00f);
    colors[ImGuiCol_TitleBg]                = ImVec4(0.08f, 0.08f, 0.10f, 1.00f);
    colors[ImGuiCol_TitleBgActive]          = ImVec4(0.08f, 0.08f, 0.10f, 1.00f);
    colors[ImGuiCol_TitleBgCollapsed]       = ImVec4(0.00f, 0.00f, 0.00f, 0.51f);
    colors[ImGuiCol_MenuBarBg]              = ImVec4(0.13f, 0.14f, 0.17f, 1.00f);
    colors[ImGuiCol_ScrollbarBg]            = ImVec4(0.02f, 0.02f, 0.02f, 0.53f);
    colors[ImGuiCol_ScrollbarGrab]          = ImVec4(0.31f, 0.31f, 0.31f, 1.00f);
    colors[ImGuiCol_ScrollbarGrabHovered]   = ImVec4(0.41f, 0.41f, 0.41f, 1.00f);
    colors[ImGuiCol_ScrollbarGrabActive]    = ImVec4(0.51f, 0.51f, 0.51f, 1.00f);
    colors[ImGuiCol_CheckMark]              = ImVec4(0.34f, 0.58f, 0.88f, 1.00f);
    colors[ImGuiCol_SliderGrab]             = ImVec4(0.34f, 0.58f, 0.88f, 1.00f);
    colors[ImGuiCol_SliderGrabActive]       = ImVec4(0.42f, 0.65f, 0.95f, 1.00f);
    colors[ImGuiCol_Button]                 = ImVec4(0.20f, 0.22f, 0.27f, 1.00f);
    colors[ImGuiCol_ButtonHovered]          = ImVec4(0.34f, 0.58f, 0.88f, 1.00f);
    colors[ImGuiCol_ButtonActive]           = ImVec4(0.26f, 0.48f, 0.77f, 1.00f);
    colors[ImGuiCol_Header]                 = ImVec4(0.20f, 0.22f, 0.27f, 1.00f);
    colors[ImGuiCol_HeaderHovered]          = ImVec4(0.34f, 0.58f, 0.88f, 1.00f);
    colors[ImGuiCol_HeaderActive]           = ImVec4(0.26f, 0.48f, 0.77f, 1.00f);
    colors[ImGuiCol_Separator]              = ImVec4(0.24f, 0.25f, 0.29f, 1.00f);
    colors[ImGuiCol_SeparatorHovered]       = ImVec4(0.34f, 0.58f, 0.88f, 1.00f);
    colors[ImGuiCol_SeparatorActive]        = ImVec4(0.26f, 0.48f, 0.77f, 1.00f);
    colors[ImGuiCol_ResizeGrip]             = ImVec4(0.34f, 0.58f, 0.88f, 0.20f);
    colors[ImGuiCol_ResizeGripHovered]      = ImVec4(0.34f, 0.58f, 0.88f, 0.67f);
    colors[ImGuiCol_ResizeGripActive]       = ImVec4(0.34f, 0.58f, 0.88f, 0.95f);
    colors[ImGuiCol_Tab]                    = ImVec4(0.13f, 0.14f, 0.17f, 1.00f);
    colors[ImGuiCol_TabHovered]             = ImVec4(0.34f, 0.58f, 0.88f, 1.00f);
    colors[ImGuiCol_TabActive]              = ImVec4(0.24f, 0.25f, 0.29f, 1.00f);
    colors[ImGuiCol_TabUnfocused]           = ImVec4(0.13f, 0.14f, 0.17f, 1.00f);
    colors[ImGuiCol_TabUnfocusedActive]     = ImVec4(0.20f, 0.22f, 0.27f, 1.00f);
    colors[ImGuiCol_DockingPreview]         = ImVec4(0.34f, 0.58f, 0.88f, 0.70f);
    colors[ImGuiCol_DockingEmptyBg]         = ImVec4(0.13f, 0.14f, 0.17f, 1.00f);
    
    style.WindowRounding = 6.0f;
    style.ChildRounding = 6.0f;
    style.FrameRounding = 4.0f;
    style.PopupRounding = 6.0f;
    style.ScrollbarRounding = 9.0f;
    style.GrabRounding = 4.0f;
    style.TabRounding = 4.0f;
}

void ApplyLightTheme(ImGuiStyle& style) {
    ImVec4* colors = style.Colors;
    colors[ImGuiCol_Text]                   = ImVec4(0.15f, 0.16f, 0.20f, 1.00f);
    colors[ImGuiCol_TextDisabled]           = ImVec4(0.60f, 0.60f, 0.60f, 1.00f);
    colors[ImGuiCol_WindowBg]               = ImVec4(0.96f, 0.96f, 0.98f, 1.00f);
    colors[ImGuiCol_ChildBg]                = ImVec4(0.96f, 0.96f, 0.98f, 1.00f);
    colors[ImGuiCol_PopupBg]                = ImVec4(0.98f, 0.98f, 1.00f, 0.96f);
    colors[ImGuiCol_Border]                 = ImVec4(0.80f, 0.82f, 0.88f, 1.00f);
    colors[ImGuiCol_BorderShadow]           = ImVec4(0.00f, 0.00f, 0.00f, 0.00f);
    colors[ImGuiCol_FrameBg]                = ImVec4(0.90f, 0.91f, 0.94f, 1.00f);
    colors[ImGuiCol_FrameBgHovered]         = ImVec4(0.84f, 0.86f, 0.92f, 1.00f);
    colors[ImGuiCol_FrameBgActive]          = ImVec4(0.78f, 0.82f, 0.90f, 1.00f);
    colors[ImGuiCol_TitleBg]                = ImVec4(0.90f, 0.91f, 0.94f, 1.00f);
    colors[ImGuiCol_TitleBgActive]          = ImVec4(0.84f, 0.86f, 0.92f, 1.00f);
    colors[ImGuiCol_TitleBgCollapsed]       = ImVec4(0.90f, 0.91f, 0.94f, 0.51f);
    colors[ImGuiCol_MenuBarBg]              = ImVec4(0.96f, 0.96f, 0.98f, 1.00f);
    colors[ImGuiCol_ScrollbarBg]            = ImVec4(0.98f, 0.98f, 1.00f, 0.53f);
    colors[ImGuiCol_ScrollbarGrab]          = ImVec4(0.69f, 0.69f, 0.69f, 1.00f);
    colors[ImGuiCol_ScrollbarGrabHovered]   = ImVec4(0.59f, 0.59f, 0.59f, 1.00f);
    colors[ImGuiCol_ScrollbarGrabActive]    = ImVec4(0.49f, 0.49f, 0.49f, 1.00f);
    colors[ImGuiCol_CheckMark]              = ImVec4(0.26f, 0.59f, 0.98f, 1.00f);
    colors[ImGuiCol_SliderGrab]             = ImVec4(0.24f, 0.52f, 0.88f, 1.00f);
    colors[ImGuiCol_SliderGrabActive]       = ImVec4(0.26f, 0.59f, 0.98f, 1.00f);
    colors[ImGuiCol_Button]                 = ImVec4(0.90f, 0.91f, 0.94f, 1.00f);
    colors[ImGuiCol_ButtonHovered]          = ImVec4(0.84f, 0.86f, 0.92f, 1.00f);
    colors[ImGuiCol_ButtonActive]           = ImVec4(0.78f, 0.82f, 0.90f, 1.00f);
    colors[ImGuiCol_Header]                 = ImVec4(0.90f, 0.91f, 0.94f, 1.00f);
    colors[ImGuiCol_HeaderHovered]          = ImVec4(0.84f, 0.86f, 0.92f, 1.00f);
    colors[ImGuiCol_HeaderActive]           = ImVec4(0.78f, 0.82f, 0.90f, 1.00f);
    colors[ImGuiCol_Separator]              = ImVec4(0.80f, 0.82f, 0.88f, 1.00f);
    colors[ImGuiCol_SeparatorHovered]       = ImVec4(0.70f, 0.72f, 0.80f, 1.00f);
    colors[ImGuiCol_SeparatorActive]        = ImVec4(0.60f, 0.62f, 0.70f, 1.00f);
    colors[ImGuiCol_ResizeGrip]             = ImVec4(0.26f, 0.59f, 0.98f, 0.20f);
    colors[ImGuiCol_ResizeGripHovered]      = ImVec4(0.26f, 0.59f, 0.98f, 0.67f);
    colors[ImGuiCol_ResizeGripActive]       = ImVec4(0.26f, 0.59f, 0.98f, 0.95f);
    colors[ImGuiCol_Tab]                    = ImVec4(0.90f, 0.91f, 0.94f, 1.00f);
    colors[ImGuiCol_TabHovered]             = ImVec4(0.84f, 0.86f, 0.92f, 1.00f);
    colors[ImGuiCol_TabActive]              = ImVec4(0.96f, 0.96f, 0.98f, 1.00f);
    colors[ImGuiCol_TabUnfocused]           = ImVec4(0.90f, 0.91f, 0.94f, 1.00f);
    colors[ImGuiCol_TabUnfocusedActive]     = ImVec4(0.96f, 0.96f, 0.98f, 1.00f);
    colors[ImGuiCol_DockingPreview]         = ImVec4(0.26f, 0.59f, 0.98f, 0.70f);
    colors[ImGuiCol_DockingEmptyBg]         = ImVec4(0.96f, 0.96f, 0.98f, 1.00f);
    
    style.WindowRounding = 6.0f;
    style.ChildRounding = 6.0f;
    style.FrameRounding = 4.0f;
    style.PopupRounding = 6.0f;
    style.ScrollbarRounding = 9.0f;
    style.GrabRounding = 4.0f;
    style.TabRounding = 4.0f;
}

int main(int, char**) {
    glfwSetErrorCallback(glfw_error_callback);
    if (!glfwInit())
        return 1;

    const char* glsl_version = "#version 130";
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 0);

    GLFWwindow* window = glfwCreateWindow(1280, 720, "OpenCAL-Studio (Research Lab)", nullptr, nullptr);
    if (window == nullptr)
        return 1;
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1); // Enable vsync

    // Setup Dear ImGui context
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO(); (void)io;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;           // Enable Docking
    io.ConfigFlags |= ImGuiConfigFlags_ViewportsEnable;         // Enable Multi-Viewport / Platform Windows

    ImGuiStyle& style = ImGui::GetStyle();
    ApplyModernTheme(style);
    float xscale, yscale;
    glfwGetWindowContentScale(window, &xscale, &yscale);
    style.ScaleAllSizes(xscale);

    ImFontConfig font_config;
    font_config.SizePixels = 13.0f * xscale;
    io.Fonts->AddFontDefault(&font_config);

    if (io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable) {
        style.WindowRounding = 0.0f;
        style.Colors[ImGuiCol_WindowBg].w = 1.0f;
    }

    // Setup Platform/Renderer backends
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init(glsl_version);

    // Initialize our modules
    RenderBuffer render_buffer;
    Grid2DRenderer renderer;
    SimulationController sim_ctrl(render_buffer);
    ViewportCamera camera;
    // Load Settings (Defaults: Particle Lenia, Light Theme, Thermodynamic)
    int current_model_idx = 2;
    int current_theme = 1;
    int current_palette = 6;
    
    std::ifstream settings_in("opencal_settings.txt");
    if (settings_in.is_open()) {
        settings_in >> current_theme >> current_model_idx >> current_palette;
    }

    if (current_theme == 1) {
        ApplyLightTheme(style);
    }
    
    ColorPalette palette(static_cast<ColorPaletteType>(current_palette));

    if (current_model_idx == 0) sim_ctrl.loadModel(std::make_unique<GameOfLifeModel>());
    else if (current_model_idx == 1) sim_ctrl.loadModel(std::make_unique<SciddicaTModel>());
    else sim_ctrl.loadModel(std::make_unique<ParticleLeniaModel>());

    sim_ctrl.start(); // Start background simulation thread

    // Main loop
    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();

        static bool is_recording_gif = false;
        static GifWriter gif_writer;
        static int gif_frames = 0;

        // Pull latest frame from background thread
        renderer.update(render_buffer, palette);

        if (is_recording_gif) {
            const auto& pixels = renderer.getPixels();
            if (!pixels.empty()) {
                // gif.h expects RGBA array
                GifWriteFrame(&gif_writer, pixels.data(), renderer.getWidth(), renderer.getHeight(), 2);
                gif_frames++;
            }
        }

        // Start the Dear ImGui frame
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        // Dockspace setup
        ImGuiWindowFlags window_flags = ImGuiWindowFlags_MenuBar | ImGuiWindowFlags_NoDocking;
        ImGuiViewport* viewport = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(viewport->WorkPos);
        ImGui::SetNextWindowSize(viewport->WorkSize);
        ImGui::SetNextWindowViewport(viewport->ID);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        window_flags |= ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove;
        window_flags |= ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus;

        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
        ImGui::Begin("DockSpace Demo", nullptr, window_flags);
        ImGui::PopStyleVar();
        ImGui::PopStyleVar(2);

        // Submit the DockSpace
        ImGuiID dockspace_id = ImGui::GetID("MyDockSpace");
        ImGui::DockSpace(dockspace_id, ImVec2(0.0f, 0.0f), ImGuiDockNodeFlags_None);

        if (ImGui::BeginMenuBar()) {
            if (ImGui::BeginMenu("File")) {
                if (ImGui::MenuItem("Exit")) glfwSetWindowShouldClose(window, true);
                ImGui::EndMenu();
            }
            ImGui::EndMenuBar();
        }
        ImGui::End();

        // 1. Viewport Window
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
        ImGui::Begin("Viewport");
        ImVec2 viewport_pos = ImGui::GetCursorScreenPos();
        ImVec2 viewport_size = ImGui::GetContentRegionAvail();

        if (renderer.getTextureID() != 0) {
            camera.processInput(viewport_pos, viewport_size, ImVec2((float)renderer.getWidth(), (float)renderer.getHeight()), sim_ctrl.getModel());

            ImVec2 p_min, p_max;
            camera.getRenderParams(ImVec2((float)renderer.getWidth(), (float)renderer.getHeight()), p_min, p_max);
            
            // Draw texture within the visible bounds determined by the camera
            ImGui::GetWindowDrawList()->AddImage(
                (ImTextureID)(uintptr_t)renderer.getTextureID(), 
                p_min, p_max
            );

            if (sim_ctrl.getModel()) {
                sim_ctrl.getModel()->drawOverlay(ImGui::GetWindowDrawList(), p_min, p_max);
            }
        }
        ImGui::End();
        ImGui::PopStyleVar();

        // 2. Timeline Panel
        ImGui::Begin("Timeline");
        ImGui::Text("Application average %.3f ms/frame (%.1f FPS)", 1000.0f / ImGui::GetIO().Framerate, ImGui::GetIO().Framerate);
        ImGui::Text("Simulation Step: %lld", sim_ctrl.getStep());
        ImGui::Separator();
        
        if (sim_ctrl.isPaused()) {
            if (ImGui::Button("Start / Play")) sim_ctrl.resume();
        } else {
            if (ImGui::Button("Pause")) sim_ctrl.pause();
        }
        ImGui::SameLine();
        if (ImGui::Button("Reset")) {
            if (sim_ctrl.getModel()) {
                sim_ctrl.pause(); // Auto-pause on reset
                sim_ctrl.resetModel();
            }
        }
        
        int tps = sim_ctrl.getTPSLimit();
        if (ImGui::SliderInt("TPS Limit", &tps, 1, 1000)) {
            sim_ctrl.setTPSLimit(tps);
        }
        ImGui::End();

        // 3. Dynamic Inspector Panel
        ImGui::Begin("Inspector");
        
        if (ImGui::CollapsingHeader("Model Selection", ImGuiTreeNodeFlags_DefaultOpen)) {
            const char* models[] = { "Conway's Game of Life", "SciddicaT (Debris Flow)", "Particle Lenia" };
            if (ImGui::Combo("Active Model", &current_model_idx, models, IM_ARRAYSIZE(models))) {
                sim_ctrl.pause(); // Auto-pause when changing models
                if (current_model_idx == 0) {
                    sim_ctrl.loadModel(std::make_unique<GameOfLifeModel>());
                } else if (current_model_idx == 1) {
                    sim_ctrl.loadModel(std::make_unique<SciddicaTModel>());
                } else if (current_model_idx == 2) {
                    sim_ctrl.loadModel(std::make_unique<ParticleLeniaModel>());
                }
            }
        }
        
        if (ImGui::CollapsingHeader("Visualization", ImGuiTreeNodeFlags_DefaultOpen)) {
            if (ImGui::Combo("UI Theme", &current_theme, "Modern Dark\0Modern Light\0")) {
                if (current_theme == 0) {
                    ApplyModernTheme(ImGui::GetStyle());
                } else {
                    ApplyLightTheme(ImGui::GetStyle());
                }
            }
            const char* items[] = { "Grayscale", "Viridis", "Jet", "Plasma", "Turbo", "Neon", "Thermodynamic", "Bioluminescent", "Forest Glow", "Aurora", "Magma Glow" };
            int current_item = static_cast<int>(palette.getType());
            if (ImGui::Combo("Palette", &current_item, items, IM_ARRAYSIZE(items))) {
                palette.setPalette(static_cast<ColorPaletteType>(current_item));
            }
            if (ImGui::Button("Reset Camera")) {
                camera.reset();
            }
            
            ImGui::Separator();
            if (is_recording_gif) {
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.8f, 0.2f, 0.2f, 1.0f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.9f, 0.3f, 0.3f, 1.0f));
            }
            if (ImGui::Button(is_recording_gif ? "Stop Recording GIF" : "🔴 Record GIF")) {
                if (!is_recording_gif) {
                    is_recording_gif = true;
                    gif_frames = 0;
                    GifBegin(&gif_writer, "output.gif", renderer.getWidth(), renderer.getHeight(), 2);
                    std::cout << "[Studio] Started recording output.gif" << std::endl;
                } else {
                    is_recording_gif = false;
                    GifEnd(&gif_writer);
                    std::cout << "[Studio] Saved output.gif (" << gif_frames << " frames)" << std::endl;
                }
            }
            if (is_recording_gif) {
                ImGui::PopStyleColor(2);
                ImGui::SameLine();
                ImGui::Text("Recording: %d frames", gif_frames);
            }
        }
        
        if (ImGui::CollapsingHeader("Model Parameters", ImGuiTreeNodeFlags_DefaultOpen)) {
            if (sim_ctrl.getModel()) {
                ImGui::Text("Model: %s", sim_ctrl.getModel()->getModelName().c_str());
                ImGui::TextWrapped("%s", sim_ctrl.getModel()->getModelDescription().c_str());
                ImGui::Separator();
                
                auto params = sim_ctrl.getModel()->getParameters();
                for (auto& p : params) {
                    if (p.type == ParameterType::Int) {
                        ImGui::SliderInt(p.name.c_str(), p.val_int, p.min_int, p.max_int);
                    } else if (p.type == ParameterType::Float) {
                        ImGui::DragFloat(p.name.c_str(), p.val_float, 0.001f, p.min_float, p.max_float, "%.4f");
                    } else if (p.type == ParameterType::Bool) {
                        ImGui::Checkbox(p.name.c_str(), p.val_bool);
                    }
                }
            }
        }
        
        if (sim_ctrl.getModel()) {
            sim_ctrl.getModel()->onImGuiRender(&sim_ctrl);
        }
        
        ImGui::End();

        // Rendering
        ImGui::Render();
        int display_w, display_h;
        glfwGetFramebufferSize(window, &display_w, &display_h);
        glViewport(0, 0, display_w, display_h);
        
        if (current_theme == 0) {
            glClearColor(0.15f, 0.16f, 0.21f, 1.0f); // Modern dark background
        } else {
            glClearColor(0.85f, 0.86f, 0.90f, 1.0f); // Modern light background
        }
        
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        if (io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable) {
            GLFWwindow* backup_current_context = glfwGetCurrentContext();
            ImGui::UpdatePlatformWindows();
            ImGui::RenderPlatformWindowsDefault();
            glfwMakeContextCurrent(backup_current_context);
        }

        glfwSwapBuffers(window);
    }

    sim_ctrl.stop();

    // Save Settings
    std::ofstream settings_out("opencal_settings.txt");
    if (settings_out.is_open()) {
        settings_out << current_theme << " " << current_model_idx << " " << static_cast<int>(palette.getType()) << "\n";
    }

    // Cleanup
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();

    glfwDestroyWindow(window);
    glfwTerminate();

    return 0;
}
