#include "planner_interface.h"

#include <chrono>
#include <cmath>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <unistd.h>

int main() {
    const int output = dup(STDOUT_FILENO);
    const int silent = open("/dev/null", O_WRONLY);
    if (output < 0 || silent < 0 || dup2(silent, STDOUT_FILENO) < 0) return 1;
    close(silent);
    FILE* reply = fdopen(output, "w");
    ego_planner::PlannerInterface planner;
    planner.initParam(.55, .60, 2.0);
    planner.initEsdfMap(10, 10, 1, .10, Eigen::Vector3d::Zero(), .20);
    fprintf(reply, "READY\n");
    fflush(reply);
    ego_planner::PathPoint pose;
    int npath, nobs;
    while (std::cin >> pose.x >> pose.y >> pose.z >> pose.v >> npath >> nobs) {
        if (npath < 3 || npath > 100 || nobs < 0 || nobs > 20000) return 2;
        std::vector<ego_planner::PathPoint> route(npath);
        std::vector<ego_planner::ObstacleInfo> obstacles;
        for (auto& point : route) {
            if (!(std::cin >> point.x >> point.y)) return 2;
        }
        for (int i = 0; i < nobs; ++i) {
            ego_planner::ObstacleInfo point{};
            if (!(std::cin >> point.x >> point.y)) return 2;
            if (std::abs(point.x - pose.x) < 4.95 && std::abs(point.y - pose.y) < 4.95) obstacles.push_back(point);
        }
        const auto start = std::chrono::steady_clock::now();
        planner.resetMap();
        planner.setGridMap(pose);
        planner.setCurrentVehiclePos(pose);
        planner.setPathPoint(route);
        planner.setObstacles(obstacles);
        planner.makePlan();
        std::vector<ego_planner::PathPoint> result;
        planner.getLocalPlanTrajResults(result);
        const double elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        fprintf(reply, "%zu %.4f", result.size(), elapsed_ms);
        for (const auto& point : result) fprintf(reply, " %.7f %.7f", point.x, point.y);
        fprintf(reply, "\n");
        fflush(reply);
    }
    fclose(reply);
}
