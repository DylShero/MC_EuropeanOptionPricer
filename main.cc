#include <math.h>
#include "PRNG.h"
#include <algorithm>
#include <iostream>
#include <omp.h>
#include <vector>

//Function definition for monte carlo simulation
double monteCarloSerial(int samples, double St0, double strike, double sigma, double r, double T);

double monteCarloParallel(int samples, double St0, double strike, double sigma, double r, double T);

double monteCarloAntithetic(int samples, double St0, double strike, double sigma, double r, double T);

double monteCarloParallelExact(int samples, double St0, double strike, double sigma, double r, double T);

int main(){
    //Example inputs
    int samples = 1000000;       //Number of simulation paths (higher = more accurate, but slower)
    double St0 = 100.0;          //Initial stock price (S_0)
    double strike = 105.0;       //Strike price (K)
    double sigma = 0.20;         //Volatility (20%)
    double r = 0.05;             //Risk-free interest rate (5%)
    double T = 1.0;

    double expectedValue = 8.0213;

    std::cout << "Running Monte Carlo simulation" << std::endl;
    std::cout << "Samples: " << samples << std::endl;

    //Call the function and store the result
    double startSerial = omp_get_wtime();
    double estimatedPriceSerial = monteCarloSerial(samples, St0, strike, sigma, r, T);
    double endSerial = omp_get_wtime();
    double valueDiffSerial = abs(expectedValue - estimatedPriceSerial);
    double serialTime = endSerial - startSerial;

    double startParallel = omp_get_wtime();
    double estimatedPriceParallel = monteCarloParallel(samples, St0, strike, sigma, r, T);
    double endParallel = omp_get_wtime();
    double valueDiffParallel = abs(expectedValue - estimatedPriceParallel);
    double parallelTime = endParallel - startParallel;

    double startAntithetic = omp_get_wtime();
    double estimatedPriceAntithetic = monteCarloAntithetic(samples, St0, strike, sigma, r, T);
    double endAntithetic = omp_get_wtime();
    double valueDiffAntithetic = abs(expectedValue - estimatedPriceAntithetic);
    double antitheticTime = endAntithetic - startAntithetic;

    double startParalleExact = omp_get_wtime();
    double estimatedPriceParallelExact = monteCarloParallelExact(samples, St0, strike, sigma, r, T);
    double endParallelExact = omp_get_wtime();
    double valueDiffParallelExact = abs(expectedValue - estimatedPriceParallelExact);
    double parallelExactTime = endParallelExact - startParalleExact;

    std::cout << "-----------------------------------" << std::endl;
    std::cout << "Estimated Option Price (Serial): €" << estimatedPriceSerial << " Took: " << serialTime << " seconds. Difference from expected = " << valueDiffSerial << std::endl;
    std::cout << "Estimated Option Price (Parallel): €" << estimatedPriceParallel << " Took: " << parallelTime << " seconds. Difference from expected = " << valueDiffParallel << std::endl;
    std::cout << "Estimated Option Price (Antithetic): €" << estimatedPriceAntithetic << " Took: " << antitheticTime << " seconds. Difference from expected = " << valueDiffAntithetic << std::endl;
    std::cout << "Estimated Option Price (Parallel Exact): €" << estimatedPriceParallelExact << " Took: " << parallelExactTime << " seconds. Difference from expected = " << valueDiffParallelExact << std::endl;

    return 0;
}


//Serial Monte Carlo implementation.
double monteCarloSerial(int samples, double St0, double strike, double sigma, double r, double T){
    double mu_t = (r - 0.5 * sigma * sigma) * T;
    double sigma_sqrt_t = sigma * sqrt(T);
    double total_payoff = 0.0;

    PRNG myGenerator(1);

    for(int i = 0; i < samples; ++i){
        double randVariate = myGenerator.getStandardNormal(); //Probably more efficient to take this outside for loop and store No. of samples worth of random numbers first.

        double S_T = St0 * exp(mu_t + sigma_sqrt_t * randVariate);

        double path_payoff = std::max(S_T - strike, 0.0);
        total_payoff += path_payoff;
    }

    total_payoff = total_payoff/samples;

    double payoff_value = exp(-r * T) * total_payoff;

    return payoff_value;
}

//Parallel Monte Carlo implementation.
double monteCarloParallel(int samples, double St0, double strike, double sigma, double r, double T){
    double mu_t = (r - 0.5 * sigma * sigma) * T;
    double sigma_sqrt_t = sigma * sqrt(T);
    double total_payoff = 0.0;

    #pragma omp parallel
    {
    //Each thread creates its own PRNG with a different seed to generate a
    // different array of random numbers.
    int thread_id = omp_get_thread_num();
    PRNG myGenerator(1 + thread_id);

    //Parallel reduction of total_payoff
    #pragma omp for reduction(+:total_payoff)
    for(int i = 0; i < samples; ++i){
        double randVariate = myGenerator.getStandardNormal(); //Probably more efficient to take this outside for loop and store No. of samples worth of random numbers first.

        double S_T = St0 * exp(mu_t + sigma_sqrt_t * randVariate);

        double path_payoff = std::max(S_T - strike, 0.0);
        total_payoff += path_payoff;
    }
    }

    total_payoff = total_payoff/samples;

    double payoff_value = exp(-r * T) * total_payoff;

    return payoff_value;
}

//Parallel monte carlo with antithetic variables to reduce variance
double monteCarloAntithetic(int samples, double St0, double strike, double sigma, double r, double T){
    double mu_t = (r - 0.5 * sigma * sigma) * T;
    double sigma_sqrt_t = sigma * sqrt(T);
    double total_payoff = 0.0;

    //Do two paths per loop so only need half the amount of samples
    int halfSamples = samples / 2;

    #pragma omp parallel
    { 
        int thread_id = omp_get_thread_num();
        PRNG myGenerator(1 + thread_id);

        #pragma omp for reduction(+:total_payoff)
        for(int i = 0; i < halfSamples; ++i){

            double Z = myGenerator.getStandardNormal(); 

            //Positive path calculation
            double S_T1 = St0 * exp(mu_t + sigma_sqrt_t * Z);
            double payoff1 = std::max(S_T1 - strike, 0.0);

            //Negative path calculation
            double S_T2 = St0 * exp(mu_t + sigma_sqrt_t * (-Z));
            double payoff2 = std::max(S_T2 - strike, 0.0);

            //Add both to total
            total_payoff += (payoff1 + payoff2);
        }
    }

    total_payoff = total_payoff / samples;

    double payoff_value = exp(-r * T) * total_payoff;

    return payoff_value;
}

double monteCarloParallelExact(int samples, double St0, double strike, double sigma, double r, double T){
    double mu_t = (r - 0.5 * sigma * sigma) * T;
    double sigma_sqrt_t = sigma * sqrt(T);
    double total_payoff = 0.0;


    //To store a list of pre-generated random variables so the paths calculated are the same as serial implementation.
    std::vector<double> randVariates(samples);
    PRNG myGenerator(1); //Same seed as serial
    
    for(int i = 0; i < samples; ++i){
        randVariates[i] = myGenerator.getStandardNormal();
    }

    //Calculate paths using pre-generated random variables
    #pragma omp parallel
    {
    #pragma omp for reduction(+:total_payoff)
    for(int i = 0; i < samples; ++i){
        double S_T = St0 * exp(mu_t + sigma_sqrt_t * randVariates[i]);

        double path_payoff = std::max(S_T - strike, 0.0);
        total_payoff += path_payoff;
    }
    }

    total_payoff = total_payoff/samples;
    double payoff_value = exp(-r * T) * total_payoff;

    return payoff_value;
}