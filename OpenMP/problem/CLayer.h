#pragma once
#include "Imagelib.h"
#include "CTensor.h"
#include <omp.h>

#define MEAN_INIT 0
#define LOAD_INIT 1

// Layer는 tensor를 입/출력으로 가지며, 특정 operation을 수행하는 Convolutional Neural Netowork의 기본 연산 단위


class Layer {
protected:
	int fK; // kernel size in K*K kernel
	int fC_in; // number of channels
	int fC_out; //number of filters
	int stride;
	int padding;
	std::string name;
public:
	Layer(std::string _name, int _fK, int _fC_in, int _fC_out, int _stride, int _padding) 
	: name(_name), fK(_fK), fC_in(_fC_in), fC_out(_fC_out), stride(_stride), padding(_padding) {}
	virtual ~Layer() {}; //가상소멸자 (참고: https://wonjayk.tistory.com/243)
	virtual Tensor3D* forward(const Tensor3D* input) = 0;
	//	virtual bool backward() = 0;
	virtual void print() const = 0;
	virtual void get_info(std::string& _name, int& _fK, int& _fC_in, int& _fC_out) const = 0;
};


class Layer_ReLU : public Layer {
public:
	Layer_ReLU(std::string _name, int _fK, int _fC_in, int _fC_out, int _stride=1, int _padding=0)
	: Layer::Layer(_name, _fK, _fC_in, _fC_out, _stride, _padding)
	{
		// (구현할 것)
		// 동작1: Base class의 생성자를 호출하여 맴버 변수를 초기화 할 것(반드시 initialization list를 사용할 것)
	}
	~Layer_ReLU() {}
	Tensor3D* forward(const Tensor3D* input) override {
		// (구현할 것)
		// 동작1: input tensor에 대해 각 element x가 양수이면 그대로 전달, 음수이면 0으로 output tensor에 전달할것    
		// 동작2: 이때, output tensor는 동적할당하여 주소값을 반환할 것
		// 함수1: Tensor3D의 맴버함수인 get_info(), get_elem(), set_elem()을 적절히 활용할 것

		int H_in, W_in, _;
		input->get_info(H_in, W_in, _);

		Tensor3D* output = new Tensor3D(H_in, W_in, fC_out);

		for (int h = 0; h < H_in; ++h)
			for (int w = 0; w < W_in; ++w)
				for (int c = 0; c < fC_out; ++c)
				{
					double x = input->get_elem(h, w, c);
					output->set_elem(h, w, c, x > 0.0 ? x : 0.0);
				}

		std::cout << name << " is finished" << std::endl;
		return output;
	};
	void get_info(std::string& _name, int& _fK, int& _fC_in, int& _fC_out) const override {
		// (구현할 것)
		// 동작: Tensor3D의 get_info()와 마찬가지로 맴버 변수들을 pass by reference로 외부에 전달
		_name = name;
		_fK = fK;
		_fC_in = fC_in;
		_fC_out = fC_out;
	}
	void print() const override {
		// (구현할 것)
		// 동작: Tensor3D의 print()와 마찬가지로 차원의 크기를 화면에 출력
		std::cout << name << ":    " << fK << "*" << fK << "*" << fC_in << "*" << fC_out << std::endl;
	}
};



class Layer_Conv : public Layer {
private:
	std::string filename_weight;
	std::string filename_bias;
	double**** weight_tensor; // fK x fK x fC_in x fC_out 크기를 가지는 4차원 배열
	double*  bias_tensor;     // fC_out 크기를 가지는 1차원 배열 (bias는 각 filter당 1개 존재)
public:
	Layer_Conv(std::string _name, int _fK, int _fC_in, int _fC_out, int _stride, int _padding, int init_type, std::string _filename_weight = "", std::string _filename_bias = "")
	: Layer::Layer(_name, _fK, _fC_in, _fC_out, _stride, _padding), filename_weight(_filename_weight), filename_bias(_filename_bias)
	{
		// (구현할 것)
		// 동작1: initialization list와 base class의 생성자를 이용하여 맴버 변수를 초기화 할 것
		// 동작2: filename_weight와 filename_bias는 LOAD_INIT 모드일 경우 해당 파일로부터 가중치/바이어스를 불러옴
		// 동작3: init() 함수는 init_type을 입력으로 받아 가중치를 초기화 함 
		
		init(init_type);
	}
	void init(int init_type) {
		// (구현할 것)
		// 동작1: init_type (MEAN_INIT 또는 LOAD_INIT)에 따라 가중치를 다른 방식으로 초기화 함
		// 동작2: MEAN_INIT의 경우 필터는 평균값을 산출하는 필터가 됨 (즉, 모든 가중치 값이 필터의 크기(fK*fK*fC_in)의 역수와 같아짐 (이때 bias는 모두 0으로 설정)
		// 동작3: LOAD_INIT의 경우 filename_weight, filename_bias의 이름을 가지는 파일의 값을 읽어 가중치에 저장(초기화) 함  
		// 함수1: dmatrix4D()와 dmatrix1D()를 사용하여 1차원, 4차원 배열을 동적 할당할 것

		weight_tensor = dmatrix4D(fK, fK, fC_in, fC_out);
		bias_tensor = dmatrix1D(fC_out);

		if (init_type == LOAD_INIT) {
			// 동작1: filename_weight와 filename_bias의 이름을 가지는 파일의 값을 읽어 가중치에 저장(초기화) 함

			std::ifstream file_weight(filename_weight);
			std::ifstream file_bias(filename_bias);

			if (!file_weight.is_open()) {
				std::cerr << "Error opening file: " << filename_weight 
                  << " - Reason: " << strerror(errno) << std::endl;
				exit(EXIT_FAILURE);
			}
			if (!file_bias.is_open()) {
				std::cerr << "Error opening file: " << filename_bias 
                  << " - Reason: " << strerror(errno) << std::endl;
				exit(EXIT_FAILURE);
			}

			double line;

			for (int c_out = 0; c_out < fC_out; c_out++)
			{
				for (int c_in = 0; c_in < fC_in; c_in++)
				{
					for (int w = 0; w < fK; w++)
					{
						for (int h = 0; h < fK; h++)
						{
							file_weight >> line;
							weight_tensor[h][w][c_in][c_out] = line;
						}
					}
				}
			}

			for (int c_out = 0; c_out < fC_out; c_out++)
			{
				file_bias >> line;
				bias_tensor[c_out] = line;
			}

			file_weight.close();
			file_bias.close();
		}

		else if (init_type == MEAN_INIT) {
			double mean_value = 1.0 / (fK * fK * fC_in);
			
			// W INIT
			for (int h = 0; h < fK; h++)
				for (int w = 0; w < fK; w++)
					for (int c_in = 0; c_in < fC_in; c_in++)
						for (int c_out = 0; c_out < fC_out; c_out++)
							weight_tensor[h][w][c_in][c_out] = mean_value;

			// b INIT
			for (int c_out = 0; c_out < fC_out; c_out++)
				bias_tensor[c_out] = 0.0;
		}
	}
	~Layer_Conv() override {
		// (구현할 것)
		// 동작1: weight_tensor와 bias_tensor를 동적 할당 해제할 것
		// 함수1: free_dmatrix4D(), free_dmatrix1D() 함수를 사용
		free_dmatrix4D(weight_tensor, fK, fK, fC_in, fC_out);
		free_dmatrix1D(bias_tensor, fC_out);
	}
	Tensor3D* forward(const Tensor3D* input) override {
		// (구현할 것)
		// 동작1: 컨볼루션 (각 위치마다 y = WX + b)를 수행
		// 동작2: output (Tensor3D type)를 먼저 동적 할당하고 연산이 완료된 다음 pointer를 반환

		int H_in, W_in, _;
		input->get_info(H_in, W_in, _);	// input의 채널값은 fC_in으로 제공됨. 

		// Padding
		int H_padded = H_in + 2 * padding;
		int W_padded = W_in + 2 * padding;
		Tensor3D* padded_input = new Tensor3D(H_padded, W_padded, fC_in);	// 생성 시 0으로 초기화되어있음.


		// 2. 원본 입력 데이터를 padded_input의 중앙에 복사
		#pragma omp parallel for collapse(2) schedule(static)
		for (int h = 0; h < H_in; ++h) {
			for (int w = 0; w < W_in; ++w) {
				for (int c = 0; c < fC_in; ++c) {
					double val = input->get_elem(h, w, c);
					padded_input->set_elem(h + padding, w + padding, c, val);
				}
			}
		}

		int H_out, W_out, C_out;
		H_out = (H_in - fK + 2 * padding) / stride + 1;
		W_out = (W_in - fK + 2 * padding) / stride + 1;
		C_out = fC_out;

		Tensor3D* output = new Tensor3D(H_out, W_out, C_out);

		#pragma omp parallel for collapse(2) schedule(static)
		for (int h = 0; h < H_out; ++h)
			for (int w = 0; w < W_out; ++w)
				for (int c = 0; c < C_out; ++c)
				{
					double Wx = 0.0;
					double b = bias_tensor[c];

					for (int fh = 0; fh < fK; ++fh)
						for (int fw = 0; fw < fK; ++fw)
							for (int fc = 0; fc < fC_in; ++fc)
							{
								int ih = h * stride + fh;
								int iw = w * stride + fw;
								
								Wx += padded_input->get_elem(ih, iw, fc) * weight_tensor[fh][fw][fc][c];
                            }

					output->set_elem(h, w, c, Wx + b);
				}
		
		delete padded_input;
		std::cout  << name << " is finished" << std::endl;

		return output;
	};
	void get_info(std::string& _name, int& _fK, int& _fC_in, int& _fC_out) const override {
		// (구현할 것)
		// 동작: Layer_ReLU와 동일
		_name = name;
		_fK = fK;
		_fC_in = fC_in;
		_fC_out = fC_out;
	}
	void print() const override {
		// (구현할 것)
		// 동작: Layer_ReLU와 동일
		std::cout << name <<":    " << fK << "*" << fK << "*" << fC_in << "*" << fC_out << std::endl;
	}
};



