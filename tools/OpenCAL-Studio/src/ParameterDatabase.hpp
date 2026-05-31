#ifndef OPENCAL_STUDIO_PARAMETER_DATABASE_HPP
#define OPENCAL_STUDIO_PARAMETER_DATABASE_HPP

#include <sqlite3.h>
#include <string>
#include <vector>
#include <iostream>
#include <mutex>

namespace OpenCAL_Studio {

struct ParameterProfile {
    int id;
    std::string profile_name;
    std::string source;
    float mu_k, sigma_k, mu_g, sigma_g, c_rep, dt;
    float speed, spread, angular_vel, oscillation;
    std::string created_at;
};

class ParameterDatabase {
private:
    sqlite3* db;
    std::mutex db_mutex;

    ParameterDatabase() : db(nullptr) {
        if (sqlite3_open("opencal_parameters_v2.db", &db) != SQLITE_OK) {
            std::cerr << "[Database] Failed to open database: " << sqlite3_errmsg(db) << std::endl;
        } else {
            const char* sql_create = R"(
                CREATE TABLE IF NOT EXISTS parameters (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    profile_name TEXT,
                    source TEXT,
                    mu_k REAL,
                    sigma_k REAL,
                    mu_g REAL,
                    sigma_g REAL,
                    c_rep REAL,
                    dt REAL,
                    speed REAL,
                    spread REAL,
                    angular_vel REAL,
                    oscillation REAL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                );
            )";
            char* err_msg = nullptr;
            if (sqlite3_exec(db, sql_create, nullptr, nullptr, &err_msg) != SQLITE_OK) {
                std::cerr << "[Database] Failed to create table: " << err_msg << std::endl;
                sqlite3_free(err_msg);
            }
        }
    }

    ~ParameterDatabase() {
        if (db) {
            sqlite3_close(db);
        }
    }

public:
    static ParameterDatabase& getInstance() {
        static ParameterDatabase instance;
        return instance;
    }

    bool saveParameter(const std::string& name, const std::string& source, 
                       float mu_k, float sigma_k, float mu_g, float sigma_g, 
                       float c_rep, float dt, float speed = 0.0f, float spread = 0.0f, float angular_vel = 0.0f, float oscillation = 0.0f) {
        std::lock_guard<std::mutex> lock(db_mutex);
        if (!db) return false;

        const char* sql = "INSERT INTO parameters (profile_name, source, mu_k, sigma_k, mu_g, sigma_g, c_rep, dt, speed, spread, angular_vel, oscillation) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);";
        sqlite3_stmt* stmt;
        if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) != SQLITE_OK) {
            std::cerr << "[Database] Prepare failed: " << sqlite3_errmsg(db) << std::endl;
            return false;
        }

        sqlite3_bind_text(stmt, 1, name.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 2, source.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_double(stmt, 3, mu_k);
        sqlite3_bind_double(stmt, 4, sigma_k);
        sqlite3_bind_double(stmt, 5, mu_g);
        sqlite3_bind_double(stmt, 6, sigma_g);
        sqlite3_bind_double(stmt, 7, c_rep);
        sqlite3_bind_double(stmt, 8, dt);
        sqlite3_bind_double(stmt, 9, speed);
        sqlite3_bind_double(stmt, 10, spread);
        sqlite3_bind_double(stmt, 11, angular_vel);
        sqlite3_bind_double(stmt, 12, oscillation);

        bool success = (sqlite3_step(stmt) == SQLITE_DONE);
        sqlite3_finalize(stmt);
        return success;
    }

    std::vector<ParameterProfile> getAllParameters() {
        std::lock_guard<std::mutex> lock(db_mutex);
        std::vector<ParameterProfile> results;
        if (!db) return results;

        const char* sql = "SELECT id, profile_name, source, mu_k, sigma_k, mu_g, sigma_g, c_rep, dt, speed, spread, angular_vel, oscillation, created_at FROM parameters ORDER BY id DESC;";
        sqlite3_stmt* stmt;
        if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) == SQLITE_OK) {
            while (sqlite3_step(stmt) == SQLITE_ROW) {
                ParameterProfile p;
                p.id = sqlite3_column_int(stmt, 0);
                p.profile_name = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1)) ? reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1)) : "";
                p.source = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 2)) ? reinterpret_cast<const char*>(sqlite3_column_text(stmt, 2)) : "";
                p.mu_k = static_cast<float>(sqlite3_column_double(stmt, 3));
                p.sigma_k = static_cast<float>(sqlite3_column_double(stmt, 4));
                p.mu_g = static_cast<float>(sqlite3_column_double(stmt, 5));
                p.sigma_g = static_cast<float>(sqlite3_column_double(stmt, 6));
                p.c_rep = static_cast<float>(sqlite3_column_double(stmt, 7));
                p.dt = static_cast<float>(sqlite3_column_double(stmt, 8));
                p.speed = static_cast<float>(sqlite3_column_double(stmt, 9));
                p.spread = static_cast<float>(sqlite3_column_double(stmt, 10));
                p.angular_vel = static_cast<float>(sqlite3_column_double(stmt, 11));
                p.oscillation = static_cast<float>(sqlite3_column_double(stmt, 12));
                p.created_at = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 13)) ? reinterpret_cast<const char*>(sqlite3_column_text(stmt, 13)) : "";
                results.push_back(p);
            }
            sqlite3_finalize(stmt);
        }
        return results;
    }

    bool deleteParameter(int id) {
        std::lock_guard<std::mutex> lock(db_mutex);
        if (!db) return false;

        const char* sql = "DELETE FROM parameters WHERE id = ?;";
        sqlite3_stmt* stmt;
        if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) != SQLITE_OK) return false;

        sqlite3_bind_int(stmt, 1, id);
        bool success = (sqlite3_step(stmt) == SQLITE_DONE);
        sqlite3_finalize(stmt);
        return success;
    }
};

} // namespace OpenCAL_Studio

#endif // OPENCAL_STUDIO_PARAMETER_DATABASE_HPP
