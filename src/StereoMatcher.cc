#include <opencv2/core/core.hpp>

class StereoMatcher {
public:
    StereoMatcher(int width, int height, float fx, float baseline);
    cv::Mat computeDepth(const cv::Mat& left, const cv::Mat& right);

private:
    cv::Ptr<cv::StereoSGBM> sgbm;
    float fx, baseline;
    int width, height;
};

StereoMatcher::StereoMatcher(int w, int h, float _fx, float _b)
    : width(w), height(h), fx(_fx), baseline(_b) {
    int num_disparities = 128;
    int block_size = 5;

    sgbm = cv::StereoSGBM::create(
        0,                          // minDisparity
        num_disparities,            // numDisparities
        block_size,                 // blockSize
        8 * block_size * block_size,// P1
        32 * block_size * block_size,// P2
        1,                          // disp12MaxDiff
        63,                         // preFilterCap
        10,                         // uniquenessRatio
        100,                        // speckleWindowSize
        32,                         // speckleRange
        cv::StereoSGBM::MODE_SGBM_3WAY
    );
}

cv::Mat StereoMatcher::computeDepth(const cv::Mat& left, const cv::Mat& right) {
    cv::Mat left_gray, right_gray;
    if (left.channels() == 3) {
        cv::cvtColor(left, left_gray, cv::COLOR_BGR2GRAY);
        cv::cvtColor(right, right_gray, cv::COLOR_BGR2GRAY);
    } else {
        left_gray = left;
        right_gray = right;
    }

    cv::Mat disparity;
    sgbm->compute(left_gray, right_gray, disparity);
    disparity.convertTo(disparity, CV_32F, 1.0 / 16.0); // SGBM outputs 16x disparity

    cv::Mat depth = cv::Mat::zeros(disparity.size(), CV_32F);
    float focal_baseline = fx * baseline;
    for (int i = 0; i < disparity.rows; ++i) {
        for (int j = 0; j < disparity.cols; ++j) {
            float d = disparity.at<float>(i, j);
            if (d > 0.1f) {
                depth.at<float>(i, j) = focal_baseline / d;
            }
        }
    }
    return depth;
}