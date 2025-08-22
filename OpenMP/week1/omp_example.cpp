%%writefile omp_example4.cpp
#include <iostream>
#include <omp.h>

int main()
{
    int use_parallel = 1;

    #pragma omp parallel if(use_parallel)
    {
        #pragma omp sections
        {
            #pragma omp section
            {
                int tid = omp_get_thread_num();
                std::cout<<"Section 1 executed by thread " << tid << std::endl;
            }

            #pragma omp section
            {
                int tid = omp_get_thread_num();
                std::cout<<"Section 2 executed by thread " << tid << std::endl;
            }

            #pragma omp section
            {
                int tid = omp_get_thread_num();
                std::cout<<"Section 3 executed by thread " << tid << std::endl;
            }

            #pragma omp section
            {
                int tid = omp_get_thread_num();
                std::cout<<"Section 4 executed by thread " << tid << std::endl;
            }
        }
    }

    return 0;
}