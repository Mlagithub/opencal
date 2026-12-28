#pragma once

#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/io/logger.hpp>

#include <bit>
#include <fstream>
#include <string>
#include <vector>

namespace opencal::io
{

    /**
     * @brief Exporter for macroscopic fields (e.g. to VTK format).
     */
    class Exporter
    {
      public:
        Exporter(const domain::MacroFieldView &macro, core::real_t dx = 1.0f,
                 core::real_t dy = 1.0f, core::real_t dz = 1.0f)
            : macro_(macro), dx_(dx), dy_(dy), dz_(dz)
        {
        }

        /**
         * @brief Writes a legacy VTK file (Structured Points).
         * @param filepath The output file path.
         * @param use_binary If true, writes in binary format; otherwise ASCII.
         */
        void write_vtk(const std::string &filepath, bool use_binary = true) const;

        // =========================================================================
        // Data descriptor API — register extra fields before exporting
        // =========================================================================

        /**
         * @brief Register a scalar field for export.
         * @param name      Field name in the VTK output.
         * @param data_ptr  Pointer to contiguous core::real_t / real_t data (num_nodes elements).
         */
        void add_scalar(const std::string &name, const core::real_t *data_ptr);

        /**
         * @brief Register a vector field for export.
         * @param name  Field name in the VTK output.
         * @param c0    X-component data pointer.
         * @param c1    Y-component data pointer.
         * @param c2    Z-component data pointer.
         */
        void add_vector(const std::string &name, const core::real_t *c0, const core::real_t *c1,
                        const core::real_t *c2);

        /**
         * @brief Register any generic field for export.
         *
         * Components are exported as individual scalars.
         */
        void add_field(domain::AnyFieldView field, const std::string &prefix = "");

        /**
         * @brief Set the output directory and case name for auto-naming.
         *
         * Files written by write_step() will be placed as:
         *   <dir>/<case_name>_<step>.vtk
         */
        void set_output_dir(const std::string &dir, const std::string &case_name);

        /**
         * @brief Write a time step using automatic file naming.
         *
         * Produces: <output_dir>/<case_name>_<step>.vtk
         * Includes all registered scalars and vectors in addition to the
         * built-in Density and Velocity fields.
         */
        void write_step(core::Index step, bool use_binary = true) const;

      private:
        /// Internal implementation shared by write_vtk() and write_step().
        void write_vtk_impl(const std::string &filepath, bool use_binary) const;

        core::real_t swap_endian(core::real_t val) const;

        void write_scalar_data(std::ofstream &out, const core::real_t *data, bool binary) const;

        void write_vector_data(std::ofstream &out, const core::real_t *ux, const core::real_t *uy,
                               const core::real_t *uz, bool binary) const;

        const domain::MacroFieldView &macro_;
        core::real_t dx_, dy_, dz_;

        // Data descriptor storage
        struct ScalarDesc
        {
            std::string name;
            const core::real_t *data;
        };
        struct VectorDesc
        {
            std::string name;
            const core::real_t *c0;
            const core::real_t *c1;
            const core::real_t *c2;
        };
        mutable std::vector<ScalarDesc> scalars_;
        mutable std::vector<VectorDesc> vectors_;

        // Output directory for auto-naming
        std::string output_dir_ = ".";
        std::string case_name_ = "output";
    };

} // namespace opencal::io
