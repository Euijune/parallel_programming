#include "ImageLib.h"
#include "CModel.h"
#include "CUtils.h"
#include <ctime>

int main() {
	Model model;

	// build model
	model.add_layer(new Layer_Conv("Conv1", 9, 1, 64, 1, 4, LOAD_INIT, "model/weights_conv1_9x9x1x64.txt", "model/biases_conv1_64.txt"));
	model.add_layer(new Layer_ReLU("Relu1", 1, 64, 64));
	model.add_layer(new Layer_Conv("Conv2", 5, 64, 32, 1, 2, LOAD_INIT, "model/weights_conv2_5x5x64x32.txt", "model/biases_conv2_32.txt"));
	model.add_layer(new Layer_ReLU("Relu2", 1, 32, 32));
	model.add_layer(new Layer_Conv("Conv3", 5, 32, 1, 1, 2, LOAD_INIT, "model/weights_conv3_5x5x32x1.txt", "model/biases_conv3_1.txt"));

	clock_t startTime = clock();
	model.test("baby_512x512_input.bmp", "baby_512x512_output_srcnn.bmp");
	clock_t endTime = clock();

	model.print_layer_info();
	model.print_tensor_info();

	//double psnr = calc_PSNR("baby_512x512_output_srcnn.bmp", "baby_512x512_input.bmp", 512, 512, 3);
	//std::cout << "PSNR: " << psnr << " dB" << std::endl;
	std::cout  << double(endTime - startTime) << " ms." << std::endl;

	return 0;
}