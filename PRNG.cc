#include "PRNG.h"
#include <random>

double mersenneTwister(unsigned long seed){
    std::mt19937 mt(seed);

    std::normal_distribution<double> dist(0.0, 1.0);

    double x = dist(mt);
    return x;
}