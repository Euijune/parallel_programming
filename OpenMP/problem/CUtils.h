#include "Imagelib.h"
#include <cmath>


void read_image(const std::string filename, std::byte*& pLoadImage, double***& dst, int& nH, int& nW, int& nC) {

    LoadBmp(filename.c_str(), &pLoadImage, nH, nW);///이미지파일 읽기

    int iB, iG, iR;
    dst = dmatrix3D(nH, nW, nC);

    std::cout << nH << " " << nW << " " << nC << std::endl;

    for (int y = 0; y < nH; y++) {
		for (int x = 0; x < nW; x++) {
			iB = std::to_integer<int>(pLoadImage[3 * nW*y + 3 * x + 0]);
			iG = std::to_integer<int>(pLoadImage[3 * nW*y + 3 * x + 1]);
			iR = std::to_integer<int>(pLoadImage[3 * nW*y + 3 * x + 2]);
            dst[y][x][0] = iR;
            dst[y][x][1] = iG;
            dst[y][x][2] = iB;
        }
    }
}

double calc_PSNR(std::string img_pred_name, std::string img_gt_name, int H, int W, int C){
    std::byte* pImgPred;
    std::byte* pImgGT;
    double*** dstPred;
    double*** dstGT;

    read_image(img_pred_name, pImgPred, dstPred, H, W, C);
    read_image(img_gt_name, pImgGT, dstGT, H, W, C);

    // debug: find max value
    double max_val = -999.9;

    for (int h = 0; h<H; ++h) {
        for (int w = 0; w<W; ++w) {
            for (int c = 0; c<C; ++c) {
                if (dstPred[h][w][c] > max_val) {
                    max_val = dstGT[h][w][c];
                }
            }
        }
    }
    std::cout << "Max value in predicted image: " << max_val << std::endl;



    if (pImgPred == nullptr || pImgGT == nullptr) {
        std::cerr << "이미지 데이터를 읽는 데 실패했습니다." << 
        "-Reason: " << strerror(errno) << std::endl;
        // 할당된 메모리가 있을 수 있으므로 안전하게 해제
        delete[] pImgPred;
        delete[] pImgGT;
        return 0.0f; // 실패를 의미하는 값 반환
    }

    // MSE
    double sse = 0.0;
    for (int h = 0; h < H; ++h)
    {
        for (int w = 0; w < W; ++w) {
            for (int c=0; c < C; ++c) {
                double diff = static_cast<int>(dstGT[h][w][c]) - static_cast<int>(dstPred[h][w][c]);
                std::cout<< "diff: " << diff << ", " << dstGT[h][w][c] << " "<<dstPred[h][w][c] << std::endl;
                sse += diff * diff;
            }
        }
    }

    if (sse == 0) {
        // 메모리 해제 후 무한대 값 반환
        delete[] pImgPred;
        delete[] pImgGT;
        return INFINITY; 
    }

    double mse = sse / (double)(H * W * C);

    std::cout<<"mse: "<<mse<<std::endl;

    // 3. PSNR 계산 (8비트 이미지 기준, MAX_I = 255)
    double max_i = 255.0;
    double psnr = 10.0 * log10((max_i * max_i) / mse);

    // 중요: read_bmp에서 동적 할당한 메모리를 반드시 해제해야 합니다.
    delete[] pImgPred;
    delete[] pImgGT;

    return psnr;
}
