#include "CUtils.h"

int main() {
	double psnr = calc_PSNR("baby_512x512_output_srcnn.bmp", "baby_512x512_input.bmp", 512, 512, 3);
	std::cout << "PSNR: " << psnr << " dB" << std::endl;

	return 0;
}