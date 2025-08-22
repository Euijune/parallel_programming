#include <iostream>
#include <omp.h>

int main()
{
	int use_parallel = 1;

	// 병렬영역 스레드 수를 4로 지정
	#pragma omp parallel if(use_parallel)
	{
		int thread_id = omp_get_thread_num();
		int total_threads = omp_get_num_threads();

		std::cout << "Hello from thread " << thread_id << " out of " << total_threads << " threads.\n";
	}

	return 0;
}
