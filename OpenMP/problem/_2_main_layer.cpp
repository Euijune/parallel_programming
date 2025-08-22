#include "ImageLib.h"
#include "CLayer.h"


void print_all_elements(const Tensor3D& tensor) {
	int nH, nW, nC;
	tensor.get_info(nH, nW, nC);
	std::cout.precision(3);
	for (int c = 0; c < nC; c++) {
		std::cout << c << "-th channel:" << std::endl;
		for (int h = 0; h < nH; h++) {
			for (int w = 0; w < nW; w++) {
				std::cout << std::setw(8) << tensor.get_elem(h, w, c);
			}
			std::cout << std::endl;
		}
	}
}

Tensor3D* read_tensor(std::string filename) {
	std::ifstream fin(filename);
	int fK = 5;
	int fC = 2;
	Tensor3D* temp = new Tensor3D(fK, fK, fC);

	for (int c = 0; c < fC; c++) {
		for (int w = 0; w < fK; w++) {
			for (int h = 0; h < fK; h++) {
				double val;
				fin >> val;
				temp->set_elem(h, w, c, val);
			}
		}
	}
	fin.close();
	return temp;
}

int main() {
	Layer* layer1 = new Layer_Conv("Conv1", 3, 3, 1, 1, 1, MEAN_INIT); 
	Layer* layer2 = new Layer_ReLU("Relu1", 1, 1, 1);

	std::cout << "(Layer information)________________" << std::endl;
	layer1->print();
	layer2->print();
	std::cout << std::endl << std::endl;

	// tensor1 ->(layer1)-> tensor2 -> (layer2) -> tensor3
	Tensor3D* tensor1 = read_tensor("tensor_5x5x2.txt");
	Tensor3D* tensor2 = layer1->forward(tensor1);
	Tensor3D* tensor3 = layer2->forward(tensor2);
	std::cout << std::endl << std::endl;

	std::cout << "(Tensor information)________________" << std::endl;
	std::cout << "[tensor1]:" << std::endl;
	tensor1->print();
	print_all_elements((*tensor1));
	std::cout << std::endl;

	std::cout << "[tensor2]:" << std::endl;
	tensor2->print();
	print_all_elements((*tensor2));
	std::cout << std::endl;

	std::cout << "[tensor3]:" << std::endl;
	tensor3->print();
	print_all_elements((*tensor3));
	std::cout << std::endl;

	return 0;
}