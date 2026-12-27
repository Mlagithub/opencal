// ============================================================================
//  test_install_headers.cpp — public header installation list gate
// ============================================================================
//
//  The install manifest is the only source of installed public headers.
//  Every header under include/OpenCAL must be listed there, and every listed
//  entry must name a real file, so adding a public header cannot silently
//  drop it from an installed package.

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace opencal
{
    namespace
    {
        namespace fs = std::filesystem;

        const fs::path source_root = fs::path(OPENCAL_SOURCE_DIR);

        std::set<std::string> installed_headers()
        {
            std::set<std::string> headers;
            std::ifstream input(source_root / "cmake" / "opencal_install_headers.cmake");
            EXPECT_TRUE(input.is_open());
            std::string line;
            while (std::getline(input, line))
            {
                const std::size_t start = line.find("include/OpenCAL/");
                if (start == std::string::npos)
                    continue;
                std::size_t end = start;
                while (end < line.size() && line[end] != ' ' && line[end] != '\t' &&
                       line[end] != ')' && line[end] != '\r')
                    ++end;
                headers.insert(line.substr(start, end - start));
            }
            return headers;
        }

        std::set<std::string> public_headers()
        {
            std::set<std::string> headers;
            const fs::path include_root = source_root / "include" / "OpenCAL";
            for (const auto &entry : fs::recursive_directory_iterator(include_root))
            {
                if (!entry.is_regular_file())
                    continue;
                const std::string suffix = entry.path().extension().string();
                if (suffix != ".hpp" && suffix != ".h" && suffix != ".cuh" && suffix != ".inl")
                    continue;
                headers.insert(fs::relative(entry.path(), source_root).generic_string());
            }
            return headers;
        }

        TEST(InstallHeaders, ManifestMatchesPublicHeaderTree)
        {
            const std::set<std::string> manifest = installed_headers();
            const std::set<std::string> public_tree = public_headers();
            ASSERT_FALSE(public_tree.empty());
            ASSERT_FALSE(manifest.empty());

            std::vector<std::string> missing;
            std::set_difference(public_tree.begin(), public_tree.end(), manifest.begin(),
                                manifest.end(), std::back_inserter(missing));
            std::vector<std::string> stale;
            std::set_difference(manifest.begin(), manifest.end(), public_tree.begin(),
                                public_tree.end(), std::back_inserter(stale));

            std::ostringstream message;
            for (const std::string &header : missing)
                message << "missing from install manifest: " << header << '\n';
            for (const std::string &header : stale)
                message << "listed but absent from include tree: " << header << '\n';
            EXPECT_TRUE(missing.empty() && stale.empty()) << message.str();
        }
    } // namespace
} // namespace opencal
