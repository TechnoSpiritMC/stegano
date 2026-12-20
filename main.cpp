#include <opencv2/opencv.hpp>
#include <iostream>
#include <utility>

static char digits[] = "0123456789";
static char smallLetters[] = "abcdefghijklmnopqrstuvwxyz ";
static char bigLetters[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ ";
static char letters[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ ";
static char symbols[] = "!@#$%^&*()_+-=[]{}|;':\",./<>? ";
static char all[] = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!@#$%^&*()_+-=[]{}|;':\",./<>? ";

#define PACK(oneChannel, version, multiSector) ((version << 2) | (multiSector << 1) | oneChannel)
#define SS3C PACK(false, 3, false) // Single Sector 3 channels
#define SS6C PACK(false, 6, false) // Single Sector 6 channels

#define AMS3C PACK(false,  3, true) // Multi Sector 3 channels
#define AMS6C PACK(false,  6, true) // Multi Sector 6 channels
#define AMS9C PACK(false,  9, true) // Multi Sector 9 channels


static char* keysets[] = {
    digits, smallLetters, bigLetters, letters, symbols, all
};
static int keysetLengths[6] = {10, 26, 26, 52, 30, 92};
#define KEYSET_COUNT 6

static cv::Vec3b pack(cv::Vec3b baseColor, int data, bool pm1, bool pm2, bool pm3) {
    int div3 = data / 3;
    int rem3 = data % 3;
    // std::cout << "div3: " << div3 << ", rem3: " << rem3 << std::endl;
    // std::cout << "pm1: " << pm1 << ", pm2: " << pm2 << ", pm3: " << pm3 << std::endl;
    // std::cout << "baseColor: " << baseColor << std::endl;
    cv::Vec3b result = {static_cast<unsigned char>(baseColor[0] + div3 * (pm1? -1: 1)), static_cast<unsigned char>(baseColor[1] + div3 * (pm2? -1: 1)), static_cast<unsigned char>(baseColor[2] + (div3 + rem3) * (pm3? -1: 1))};
    // std::cout << "result: " << result << std::endl << std::endl << std::endl;
    return result;
}

static int diff(cv::Vec3b base, cv::Vec3b data) {
    return abs(base[0] - data[0]) + abs(base[1] - data[1]) + abs(base[2] - data[2]);
}

static int firstIndexOf(char c, const char* list) {
    int i = 0;
    while (list[i] != '\0') {
        if (list[i] == c) {
            return i + 1;
        }
        i++;
    }
    return -1;
}

static bool in(char c, const char* alphabet) {
    for (int i = 0; alphabet[i] != '\0'; i++) {
        if (alphabet[i] == c) {
            return true;
        }
    }
    return false;
}

static int getSmallestKeyset(const std::string& message) {
    char** alphabets = (char**)malloc(6 * sizeof(char*));
    alphabets[0] = digits;
    alphabets[1] = smallLetters;
    alphabets[2] = bigLetters;
    alphabets[3] = letters;
    alphabets[4] = symbols;
    alphabets[5] = all;

    for (int i = 0; i < 6; i++) {
        bool inside = true;
        for (char c : message) {
            if (!in(c, alphabets[i])) {
                inside = false;
                break;
            }
        }
        if (inside) {
            return i;
        }
    }

    return -1;
}

typedef struct {
    float threshold;
    int uniqueColors;
    float avgPixelsPerColor;
} ImageSpecs;

#define CONTRAST_THRESHOLD 50


static ImageSpecs fullThresholdInfo(const cv::Mat& image) {
    bool seen[6][6][6] = {};
    int uniqueColors = 0;

    for (int y = 0; y < image.rows; y++) {
        const auto* row = image.ptr<cv::Vec3b>(y);

        for (int x = 0; x < image.cols; x++) {
            int r = row[x][0] / CONTRAST_THRESHOLD;
            int g = row[x][1] / CONTRAST_THRESHOLD;
            int b = row[x][2] / CONTRAST_THRESHOLD;

            if (!seen[r][g][b]) {
                seen[r][g][b] = true;
                uniqueColors++;
            }
        }
    }

    float score =
        static_cast<float>(image.rows) * image.cols
        / uniqueColors;

    std::cout << "Number of colors: " << uniqueColors << '\n'
              << "Average pixels per color: " << score << '\n';

    return (ImageSpecs) {.threshold = score, .uniqueColors = uniqueColors, .avgPixelsPerColor = score};
}

static float computeThreshold(const cv::Mat& image) {
    return fullThresholdInfo(image).threshold;
}


template <typename T>
static float avg(std::list<T> list) {
    float sum = 0;
    for (T item : list) {
        sum += item;
    }
    return sum / list.size();
}


typedef struct {
    int startX;
    int startY;
    int length;
    float averageBW;
    cv::Vec3b color;
} sector;

static float score(const sector& s, const int desiredLength) {
    float brightnessScore = 1.0f -
        std::abs(s.averageBW - 127.0f) / 127.0f;

    return s.length * brightnessScore * (desiredLength <= s.length);
}


static sector findBestSector(
    cv::Mat& image,
    int desiredLength,
    float threshold
) {
    if (image.empty() || image.type() != CV_8UC3) {
        throw std::runtime_error("Invalid image");
    }

    if (threshold <= 1.0f) {
        throw std::runtime_error("Threshold must be greater than 1");
    }

    float tolerance = std::sqrt(threshold) / std::log10(threshold);

    double sumRed = 0;
    double sumGreen = 0;
    double sumBlue = 0;

    int length = 0;
    cv::Vec2i startPosition;

    sector bestSector{};
    float bestScore = -1;

    auto finalizeSector = [&]() {
        if (length == 0) return;

        float avgRed = sumRed / length;
        float avgGreen = sumGreen / length;
        float avgBlue = sumBlue / length;

        float averageBW = (avgRed + avgGreen + avgBlue) / 3.0f;

        sector current = {
            startPosition[1],
            startPosition[0],
            length,
            averageBW,
            {
                static_cast<uint8_t>(avgRed),
                static_cast<uint8_t>(avgGreen),
                static_cast<uint8_t>(avgBlue)
            }
        };

        float currentScore = score(current, desiredLength);

        if (currentScore > bestScore) {
            bestScore = currentScore;
            bestSector = current;
        }
    };

    for (int y = 0; y < image.rows; y++) {
        const cv::Vec3b* row = image.ptr<cv::Vec3b>(y);

        for (int x = 0; x < image.cols; x++) {
            cv::Vec3b pixel = row[x];

            float r = pixel[0];
            float g = pixel[1];
            float b = pixel[2];

            if (length == 0) {
                startPosition = cv::Vec2i(y, x);

                sumRed = r;
                sumGreen = g;
                sumBlue = b;

                length = 1;
                continue;
            }

            float avgRed = sumRed / length;
            float avgGreen = sumGreen / length;
            float avgBlue = sumBlue / length;

            float dr = r - avgRed;
            float dg = g - avgGreen;
            float db = b - avgBlue;

            float distance = std::sqrt(dr * dr + dg * dg + db * db);

            if (distance <= tolerance) {
                sumRed += r;
                sumGreen += g;
                sumBlue += b;
                length++;
            } else {
                finalizeSector();

                startPosition = cv::Vec2i(y, x);

                sumRed = r;
                sumGreen = g;
                sumBlue = b;

                length = 1;
            }
        }
    }

    // Don't forget the final sector!
    finalizeSector();

    if (bestScore < 0) {
        throw std::runtime_error("No sectors found");
        //todo: Multi sector sequential encoding?
    }

    return bestSector;
}

template<typename T>
static int firstIndexOf(std::vector<T> vec, T value) {
    return std::distance(vec.begin(), std::min_element(vec.begin(), vec.end()));
}

static std::vector<sector> findMultipleSectors(
    cv::Mat& image,
    int desiredLength,
    float threshold,
    int count
) {
    if (image.empty() || image.type() != CV_8UC3) {
        throw std::runtime_error("Invalid image");
    }

    if (threshold <= 1.0f) {
        throw std::runtime_error("Threshold must be greater than 1");
    }

    float tolerance = std::sqrt(threshold) / std::log10(threshold);

    double sumRed = 0;
    double sumGreen = 0;
    double sumBlue = 0;

    int length = 0;
    cv::Vec2i startPosition;

    std::vector<sector> sectors(count);
    std::vector<float> bestSectors(count, -1.0);
    float minScore = -1.0;

    auto finalizeSector = [&]() {
        if (length == 0) return;

        float avgRed = sumRed / length;
        float avgGreen = sumGreen / length;
        float avgBlue = sumBlue / length;

        float averageBW = (avgRed + avgGreen + avgBlue) / 3.0f;

        sector current = {
            startPosition[1],
            startPosition[0],
            length,
            averageBW,
            {
                static_cast<uint8_t>(avgRed),
                static_cast<uint8_t>(avgGreen),
                static_cast<uint8_t>(avgBlue)
            }
        };

        float currentScore = score(current, desiredLength);

        if (currentScore > minScore) {
            int minimumScoreIndex = firstIndexOf<float>(bestSectors, minScore);
            bestSectors[minimumScoreIndex] = currentScore;
            sectors[minimumScoreIndex] = current;
            minScore = *std::min_element(bestSectors.begin(), bestSectors.end());
        }
    };

    for (int y = 0; y < image.rows; y++) {
        const cv::Vec3b* row = image.ptr<cv::Vec3b>(y);

        for (int x = 0; x < image.cols; x++) {
            cv::Vec3b pixel = row[x];

            float r = pixel[0];
            float g = pixel[1];
            float b = pixel[2];

            if (length == 0) {
                startPosition = cv::Vec2i(y, x);

                sumRed = r;
                sumGreen = g;
                sumBlue = b;

                length = 1;
                continue;
            }

            float avgRed = sumRed / length;
            float avgGreen = sumGreen / length;
            float avgBlue = sumBlue / length;

            float dr = r - avgRed;
            float dg = g - avgGreen;
            float db = b - avgBlue;

            float distance = std::sqrt(dr * dr + dg * dg + db * db);

            if (distance <= tolerance && length < desiredLength) {
                sumRed += r;
                sumGreen += g;
                sumBlue += b;
                length++;
            } else {
                finalizeSector();

                startPosition = cv::Vec2i(y, x);

                sumRed = r;
                sumGreen = g;
                sumBlue = b;

                length = 1;
            }
        }
    }

    // Don't forget the final sector!
    finalizeSector();

    if (bestScore < 0) {
        throw std::runtime_error("No sectors found");
        //todo: Multi sector sequential encoding?
    }

    return bestSector;
}

static void fillSector(cv::Mat& image, sector& sector) {
    int starX = sector.startX;
    int startY = sector.startY;
    int imageWidth = image.cols;
    int imageHeight = image.rows;

    cv::Vec3b color = sector.color;

    for (int incex = 0; incex < sector.length; incex++) {
        int x = (starX + incex) % imageWidth;
        int y = startY + (starX + incex) / imageWidth;

        if (x >= 0 && x < imageWidth && y >= 0 && y < imageHeight) {
            image.at<cv::Vec3b>(y, x) = color;
        }
    }
}


namespace ss3c {
/// Decodes a message using a single sector and three colors
static void decodeSS3C(cv::Mat& image) {
    int imageWidth = image.cols;
    int imageHeight = image.rows;

    cv::cvtColor(image, image, cv::COLOR_BGR2RGB);

    auto _startX = image.at<cv::Vec3b>(0, 0);
    auto _startY = image.at<cv::Vec3b>(0, 1);

    int startX = (_startX[0] << 16) | (_startX[1] << 8) | _startX[2];
    int startY = (_startY[0] << 16) | (_startY[1] << 8) | _startY[2];

    auto data   = image.at<cv::Vec3b>(0, 2);

    std::cout << "Decoded image header data" << std::endl;
    std::cout << "Start X: " << startX << std::endl;
    std::cout << "Start Y: " << startY << std::endl;
    std::cout << "Coefficients: " << static_cast<int>(data[0]) << std::endl;
    std::cout << "Best keyset: " << static_cast<int>(data[1]) << std::endl;
    std::cout << "Algorithm flags: " << static_cast<int>(data[2]) << std::endl;

    if (data[2] != SS3C) {
        std::cout << "Wrong algorithm: decoding " << static_cast<int>(data[2]) << " with " << SS3C << " (SS3C) algorithm." << std::endl;
        throw std::runtime_error("Wrong algorithm");
    }

    int coefficients = data[0];
    // Coefficients: 00000rgb
    const int bestKeyset = data[1];

    auto baseColor = image.at<cv::Vec3b>(0, 3);
    int baseRed = baseColor[0];
    int baseGreen = baseColor[1];
    int baseBlue = baseColor[2];

    int index = 0;
    std::string message;

    std::cout << "Decoded image header data" << std::endl;

    while (index < imageWidth * imageHeight) {
        int x = (startX + index) % imageWidth;
        int y = startY + (startX + index) / imageWidth;

        auto pixelValue = image.at<cv::Vec3b>(y, x);
        int offsetValue =
            std::abs(pixelValue[0] - baseRed) +
            std::abs(pixelValue[1] - baseGreen) +
            std::abs(pixelValue[2] - baseBlue) - 1;

        if (offsetValue == -1) {
            break;
        }

        char c = keysets[bestKeyset][offsetValue];
        message.append(&c);
        index++;

        std::cout << "Offset value: " << offsetValue << std::endl;
        std::cout << "Decoded character: " << c << std::endl;

    }

    std::cout << message << std::endl;
}
/// Encodes a message using a single sector and three colors
static void encodeSS3C(const std::string& message, cv::Mat& image) {

    int imageWidth = image.cols;
    int imageHeight = image.rows;

    int bestKeyset = getSmallestKeyset(message);
    cv::cvtColor(image, image, cv::COLOR_BGR2RGB);

    float threshold = computeThreshold(image);
    sector bestSector = findBestSector(image, message.size() + 1, threshold);
    std::cout << "Best sector found!" << std::endl;
    std::cout << "Threshold: " << threshold << std::endl;
    std::cout << "Best sector length: " << bestSector.length << std::endl;
    std::cout << "Best sector average brightness: " << bestSector.averageBW << std::endl;
    std::cout << "Best sector RGB: " << static_cast<int>(bestSector.color[0]) << ", " << static_cast<int>(bestSector.color[1]) << ", " << static_cast<int>(bestSector.color[2]) << std::endl;
    std::cout << "Best sector position: x" << bestSector.startX << ", y" << bestSector.startY << std::endl;

    fillSector(image, bestSector);

    int baseRed = bestSector.color[0];
    int baseGreen = bestSector.color[1];
    int baseBlue = bestSector.color[2];

    int maxOffset = static_cast<int>(keysetLengths[bestKeyset] / 3) + 1;
    int redCoefficient = baseRed + maxOffset > 255? -1: 1;
    int greenCoefficient = baseGreen + maxOffset > 255? -1: 1;
    int blueCoefficient = baseBlue + maxOffset > 255? -1: 1;

    int charidx = 0;

    if (bestKeyset == -1) {
        throw std::runtime_error("No keyset found");
    }

    for (char c: message) {
        int charValue = firstIndexOf(c, keysets[bestKeyset]) + 1;
        if (charValue == -1) {
            throw std::runtime_error("Eh wth happened here?");
        }

        int div3 = charValue / 3;
        int rem = charValue % 3;

        int red = baseRed + div3 * redCoefficient;
        int green = baseGreen + div3 * greenCoefficient;
        int blue = baseBlue + (div3 + rem) * blueCoefficient;

        int x = (bestSector.startX + charidx) % imageWidth;
        int y = bestSector.startY + (int)((bestSector.startX + charidx) / imageWidth);

        image.at<cv::Vec3b>(y, x) = cv::Vec3b(red, green, blue);

        charidx++;
        std::cout << "charidx: " << charidx << std::endl;
        std::cout << "Encoded character " << c << " as index " << charValue << std::endl;
    }

    std::cout << "Exited loop" << std::endl;


    int x = (bestSector.startX + charidx) % imageWidth;
    int y = bestSector.startY + (int)((bestSector.startX + charidx) / imageWidth);
    image.at<cv::Vec3b>(y, x) = cv::Vec3b(baseRed, baseGreen, baseBlue);

    const auto startX = cv::Vec3b(
        static_cast<unsigned char>((bestSector.startX>>16) & 0xff),
        static_cast<unsigned char>((bestSector.startX>>8) & 0xff),
        static_cast<unsigned char>(bestSector.startX & 0xff)
    );
    const auto startY = cv::Vec3b(
        static_cast<unsigned char>((bestSector.startY>>16) & 0xff),
        static_cast<unsigned char>((bestSector.startY>>8) & 0xff),
        static_cast<unsigned char>(bestSector.startY & 0xff)
    );

    image.at<cv::Vec3b>(0, 0) = startX;
    image.at<cv::Vec3b>(0, 1) = startY;
    image.at<cv::Vec3b>(0, 2) = cv::Vec3b((redCoefficient == -1) << 2 | (greenCoefficient == -1) << 1 | (blueCoefficient == -1), bestKeyset, SS3C);
    image.at<cv::Vec3b>(0, 3) = bestSector.color;

    cv::cvtColor(image, image, cv::COLOR_RGB2BGR);
    cv::imwrite("output.png", image);
    std::cout << "Saved image!" << std::endl;

}
}
namespace ss6c {
    /// Decodes a message using a single sector and three colors
static void decodeSS6C(cv::Mat& image) {
    int imageWidth = image.cols;
    int imageHeight = image.rows;

    cv::cvtColor(image, image, cv::COLOR_BGR2RGB);

    auto _startX = image.at<cv::Vec3b>(0, 0);
    auto _startY = image.at<cv::Vec3b>(0, 1);

    int startX = (_startX[0] << 16) | (_startX[1] << 8) | _startX[2];
    int startY = (_startY[0] << 16) | (_startY[1] << 8) | _startY[2];

    auto data   = image.at<cv::Vec3b>(0, 2);

    std::cout << "Decoded image header data" << std::endl;
    std::cout << "Start X: " << startX << std::endl;
    std::cout << "Start Y: " << startY << std::endl;
    std::cout << "Coefficients: " << static_cast<int>(data[0]) << std::endl;
    std::cout << "Best keyset: " << static_cast<int>(data[1]) << std::endl;
    std::cout << "Algorithm flags: " << static_cast<int>(data[2]) << std::endl;

    if (data[2] != SS6C) {
        std::cout << "Wrong algorithm: decoding " << static_cast<int>(data[2]) << " with " << SS6C << " (SS6C) algorithm." << std::endl;
        throw std::runtime_error("Wrong algorithm");
    }

    int coefficients = data[0];
    // Coefficients: 00000rgb
    const int bestKeyset = data[1];

    auto baseColor = image.at<cv::Vec3b>(0, 3);
    int baseRed = baseColor[0];
    int baseGreen = baseColor[1];
    int baseBlue = baseColor[2];

    int index = 0;
    std::string message;

    std::cout << "Decoded image header data" << std::endl;

    auto extractPixelData = [&](cv::Vec3b& pixel) {
        int offsetValue =
        std::abs(pixel[0] - baseRed) +
        std::abs(pixel[1] - baseGreen) +
        std::abs(pixel[2] - baseBlue);

        if (offsetValue == -1) {
            return -1;
        }

        return offsetValue;
    };

    while (index < imageWidth * imageHeight) {

        int sum = 0;

        for (int i = 0; i < 2; i++) {
            int x = (startX + index) % imageWidth;
            int y = startY + (startX + index) / imageWidth;

            int pixelValue = extractPixelData(image.at<cv::Vec3b>(y, x));

            std::cout << "Pixel value: " << pixelValue << std::endl;

            if (pixelValue == -1) {
                goto end;
            }
            sum += pixelValue;
            index++;
        }

        sum--;

        if (sum == -1) {
            goto end;
        }

        char c = keysets[bestKeyset][sum];
        message += c;

        std::cout << "Offset value: " << sum << std::endl;
        std::cout << "Decoded character: " << c << std::endl;

    }

    end:
    std::cout << message << std::endl;
}

/// Encodes a message using a single sector and three colors
static void encodeSS6C(const std::string& message, cv::Mat& image) {

    int imageWidth = image.cols;
    int imageHeight = image.rows;

    int bestKeyset = getSmallestKeyset(message);
    cv::cvtColor(image, image, cv::COLOR_BGR2RGB);

    float threshold = computeThreshold(image);
    sector bestSector = findBestSector(image, message.size() * 2 + 2, threshold);
    std::cout << "Best sector found!" << std::endl;
    std::cout << "Threshold: " << threshold << std::endl;
    std::cout << "Best sector length: " << bestSector.length << std::endl;
    std::cout << "Best sector average brightness: " << bestSector.averageBW << std::endl;
    std::cout << "Best sector RGB: " << static_cast<int>(bestSector.color[0]) << ", " << static_cast<int>(bestSector.color[1]) << ", " << static_cast<int>(bestSector.color[2]) << std::endl;
    std::cout << "Best sector position: x" << bestSector.startX << ", y" << bestSector.startY << std::endl;

    fillSector(image, bestSector);

    int baseRed = bestSector.color[0];
    int baseGreen = bestSector.color[1];
    int baseBlue = bestSector.color[2];

    int maxOffset = static_cast<int>(keysetLengths[bestKeyset] / 6) + 5;
    int redCoefficient = baseRed + maxOffset > 255? -1: 1;
    int greenCoefficient = baseGreen + maxOffset > 255? -1: 1;
    int blueCoefficient = baseBlue + maxOffset > 255? -1: 1;

    int charidx = 0;

    if (bestKeyset == -1) {
        throw std::runtime_error("No keyset found");
    }

    for (char c: message) {

        int charValue = firstIndexOf(c, keysets[bestKeyset]) + 1;
        if (charValue == -1) {
            throw std::runtime_error("Eh wth happened here?");
        }

        int div6 = charValue / 6;
        int rem = charValue % 6;

        int red = baseRed + div6 * redCoefficient;
        int green = baseGreen + div6 * greenCoefficient;
        int blue = baseBlue + div6 * blueCoefficient;

        int x = (bestSector.startX + charidx) % imageWidth;
        int y = bestSector.startY + (int)((bestSector.startX + charidx) / imageWidth);

        image.at<cv::Vec3b>(y, x) = cv::Vec3b(red, green, blue);
        charidx++;

        red = baseRed + div6 * redCoefficient;
        green = baseGreen + div6 * greenCoefficient;
        blue = baseBlue + (div6 + rem) * blueCoefficient;

        x = (bestSector.startX + charidx) % imageWidth;
        y = bestSector.startY + (int)((bestSector.startX + charidx) / imageWidth);

        image.at<cv::Vec3b>(y, x) = cv::Vec3b(red, green, blue);
        charidx++;

        std::cout << "charidx: " << charidx << std::endl;
        std::cout << "Encoded character " << c << " as index " << charValue << std::endl;
    }

    std::cout << "Exited loop" << std::endl;

    for (int i = 0; i < 2; i++)
    {
        int x = (bestSector.startX + charidx) % imageWidth;
        int y = bestSector.startY + (int)((bestSector.startX + charidx) / imageWidth);
        image.at<cv::Vec3b>(y, x) = cv::Vec3b(baseRed, baseGreen, baseBlue);

        charidx++;
    }

    const auto startX = cv::Vec3b(
        static_cast<unsigned char>((bestSector.startX>>16) & 0xff),
        static_cast<unsigned char>((bestSector.startX>>8) & 0xff),
        static_cast<unsigned char>(bestSector.startX & 0xff)
    );
    const auto startY = cv::Vec3b(
        static_cast<unsigned char>((bestSector.startY>>16) & 0xff),
        static_cast<unsigned char>((bestSector.startY>>8) & 0xff),
        static_cast<unsigned char>(bestSector.startY & 0xff)
    );

    image.at<cv::Vec3b>(0, 0) = startX;
    image.at<cv::Vec3b>(0, 1) = startY;
    image.at<cv::Vec3b>(0, 2) = cv::Vec3b((redCoefficient == -1) << 2 | (greenCoefficient == -1) << 1 | (blueCoefficient == -1), bestKeyset, SS6C);
    image.at<cv::Vec3b>(0, 3) = bestSector.color;

    cv::cvtColor(image, image, cv::COLOR_RGB2BGR);
    cv::imwrite("output.png", image);
    std::cout << "Saved image!" << std::endl;

}
}

namespace ams {
#define MODE_ENCODE 0
#define MODE_DECODE 1
#define CHECKSUM_CHECKS 5
    class AMS {
    public:
        int mode;
        cv::Mat& image;
        sector sec;
        int sectorLength;
        cv::Vec3b* flatImage;
        int imageLength;

        AMS(cv::Mat& image, int mode) : image(image) {
            this->image = image;
            this->mode = mode;

            flatImage = new cv::Vec3b[image.rows * image.cols];
            imageLength = image.rows * image.cols;
            for (int x = 0; x < image.rows; x++) {
                for (int y = 0; y < image.cols; y++) {
                    auto pixel = image.at<cv::Vec3b>(x, y);
                    flatImage[(x * image.cols + y)] = pixel;
                }
            }
        }

        static int computeChecksum(const std::string& message) {
            int checksum = 0;
            int checks[CHECKSUM_CHECKS] = {2, 3, 5, 7, 11};
            int sum = 0;
            for (const char c: message) {
                sum += c;
            }
            for (int i = 0; i < CHECKSUM_CHECKS; i++) {
                checksum |= (sum % checks[i] == 0) << i;
            }
            return checksum;
        }

        ~AMS() {
            delete[] flatImage;
        }

        bool findSector(int length) {
            float threshold = computeThreshold(image);
            sector bestSector = findBestSector(image, length, threshold);
            if (bestSector.length == 0) {
                return false;
            }
            sectorLength = bestSector.length;
            sec = bestSector;
            return true;
        }

        void encode(const std::string& message) {
            int keyset = getSmallestKeyset(message);
            if (!findSector(message.length() + 12)) {
                throw std::runtime_error("Failed to find suitable sector");
            }

            int flatStartIndex = sec.startY * image.cols + sec.startX;
            int checksum = computeChecksum(message);

            int max = std::max(keysetLengths[keyset] / 3, checksum);

            bool pm1, pm2, pm3;
            pm1 = (sec.color[0] + max) > 255;
            pm2 = (sec.color[1] + max) > 255;
            pm3 = (sec.color[2] + max) > 255;

            std::cout << "SETTING BASE COLOR" << std::endl << std::endl;

            for (int i = 0; i < sec.length; i++) {
                flatImage[flatStartIndex + i] = pack(sec.color, 0, pm1, pm2, pm3);
            }

            std::cout << "SETTING FLAGS" << std::endl << std::endl;

            int idx = 0;
            flatImage[flatStartIndex + idx++] = pack(sec.color, 0, pm1, pm2, pm3);
            flatImage[flatStartIndex + idx++] = pack(sec.color, 3, pm1, pm2, pm3);
            flatImage[flatStartIndex + idx++] = pack(sec.color, 6, pm1, pm2, pm3);
            flatImage[flatStartIndex + idx++] = pack(sec.color, 3, pm1, pm2, pm3);
            flatImage[flatStartIndex + idx++] = pack(sec.color, keyset, pm1, pm2, pm3);
            flatImage[flatStartIndex + idx++] = pack(sec.color, checksum, pm1, pm2, pm3);

            std::cout << "SETTING DATA" << std::endl << std::endl;

            for (char c: message) {
                std::cout << "c: " << c << std::endl;
                flatImage[flatStartIndex + idx++] = pack(sec.color, firstIndexOf(c, keysets[keyset]), pm1, pm2, pm3);
            }

            std::cout << "SETTING END FLAGS" << std::endl << std::endl;

            flatImage[flatStartIndex + idx++] = pack(sec.color, 0, pm1, pm2, pm3);
            flatImage[flatStartIndex + idx++] = pack(sec.color, checksum, pm1, pm2, pm3);
            flatImage[flatStartIndex + idx++] = pack(sec.color, 3, pm1, pm2, pm3);
            flatImage[flatStartIndex + idx++] = pack(sec.color, 6, pm1, pm2, pm3);
            flatImage[flatStartIndex + idx++] = pack(sec.color, 3, pm1, pm2, pm3);

            std::cout << "Encoded sector: " << sec.startX << ", " << sec.startY << std::endl;
            // flatImage[flatStartIndex - 1] = cv::Vec3b(0, 0, 0);
            std::cout << "Encoded flatStartIndex: " << flatStartIndex << std::endl;

        }

        void finish() {
            for (int x = 0; x < image.rows; x++) {
                for (int y = 0; y < image.cols; y++) {
                    image.at<cv::Vec3b>(x, y) = flatImage[(x * image.cols + y)];
                }
            }
        }

        // Encoded image structure
        // [BASE][BASE+3][BASE+6][BASE+3][BASE+KEYSET][BASE+CHECKSUM][DATA...][TERMINATOR][BASE+CHECKSUM][BASE+3][BASE+6][BASE+3]
        //   0     1       2        3          5            6          ...        n-4            n-3        n-2     n-1     n

        // TERMINATOR has offset 0 (= base color)
        std::string findEncodedSector() {

            std::vector<int> sectorCandidates = lookForPattern({0, 3, 6, 3}, 13);

            for (const int startFlatIndex: sectorCandidates) {
                std::cout << "Checking sector: " << startFlatIndex << std::endl;

                // Check whether the sector is valid (presumed length is not out of bounds)
                cv::Vec3b base = flatImage[startFlatIndex];

                int index = 0;

                if (
                    !expect(flatImage[startFlatIndex + index++], base, 0) ||
                    !expect(flatImage[startFlatIndex + index++], base, 3) ||
                    !expect(flatImage[startFlatIndex + index++], base, 6) ||
                    !expect(flatImage[startFlatIndex + index++], base, 3)) {
                    // std::cout << "Sector is invalid (invalid start). Start offsets were off." << std::endl;
                    continue;
                    } // Check whether the first 4 condition block is good.

                int keyset = diff(base, flatImage[startFlatIndex + index++]);
                if (keyset >= KEYSET_COUNT) {
                    std::cout << "Sector is invalid (invalid keyset)" << std::endl;
                    continue;
                }
                int checksum = diff(base, flatImage[startFlatIndex + index++]);

                std::list<int> offsets;
                do {
                    cv::Vec3b currentPixel = flatImage[startFlatIndex + index++];
                    int d= diff(base, currentPixel);
                    if (d == 0) {
                        break;
                    }

                    offsets.push_back(d);
                } while (index + startFlatIndex < imageLength);

                std::string message;
                for (int o: offsets) {
                    message += keysets[keyset][o-1];
                }

                if (!expect(flatImage[startFlatIndex + index++], base, checksum)) {
                    std::cout << "Sector is invalid (invalid second checksum)" << std::endl;
                    // std::cout << "Expected checksum: " << checksum << std::endl;
                    // std::cout << "Message checksum: " << computeChecksum(message) << std::endl;
                    // std::cout << "Decoded message: " << message << std::endl;
                    // std::cout << "Parsed checksum: " << diff(base, flatImage[startFlatIndex + index - 1]) << std::endl;
                }

                if (
                    !expect(flatImage[startFlatIndex + index++], base, 3) ||
                    !expect(flatImage[startFlatIndex + index++], base, 6) ||
                    !expect(flatImage[startFlatIndex + index++], base, 3)) {
                    std::cout << "Sector is invalid (Invalid end block)" << std::endl;
                        continue;
                } // Check whether the second checksum is right and whether the last 3 conditions are good.


                int expectedChecksum = computeChecksum(message);
                if (expectedChecksum != checksum) {
                    std::cout << "Wrong message checksum for message: " << message << ". Expected checksum: " << expectedChecksum << ", got: " << checksum << std::endl;
                    continue;
                }

                return message;
            }

            return "Meh... Couldn't find a mesage..";
        }

    private:

        std::vector<int> lookForPattern(const std::vector<char>& _offsets, int minimumLength) {
            int offsetCount = _offsets.size();
            char offsets[offsetCount];
            for (int i = 0; i < offsetCount; i++) {
                offsets[i] = _offsets[i];
            }

            std::vector<int> results;

            for (int i = 0; i < imageLength - offsetCount; i++) {

                cv::Vec3b base = flatImage[i];
                bool right = true;

                for (int patternI = 0; patternI < offsetCount; patternI++) {
                    char expectedOffset = offsets[patternI];
                    int d = diff(base, flatImage[i + patternI]);
                    if (d != expectedOffset) {
                        right = false;
                        break;
                    }
                }
                if (right) {
                    results.push_back(i);
                }
            }

            return results;
        }

        static bool expect(const cv::Vec3b& element, const cv::Vec3b& base, const int expectedOffset) {
            if (expectedOffset == 0 && element == base) {
                // std::cout << "Expected offset: 0, got offset 0." << std::endl;
                return true;
            }
            if (diff(base, element) != expectedOffset) {
                // std::cout << "Expected offset: " << expectedOffset << ", got offset: " << diff(base, element) << std::endl;
                return false;
            }
            return true;
        }

        static std::list<sector> findPossibleSectors(cv::Mat& image, int minimumLength, float threshold) {
            if (image.empty() || image.type() != CV_8UC3) {
                throw std::runtime_error("Invalid image");
            }

            if (threshold <= 1.0f) {
                throw std::runtime_error("Threshold must be greater than 1");
            }

            float tolerance = std::sqrt(threshold) / std::log10(threshold);

            double sumRed = 0;
            double sumGreen = 0;
            double sumBlue = 0;

            int length = 0;
            cv::Vec2i startPosition;

            std::list<sector> suitableSectors;

            auto finalizeSector = [&]() {
                if (length == 0 || length < minimumLength) return;

                float avgRed = sumRed / length;
                float avgGreen = sumGreen / length;
                float avgBlue = sumBlue / length;

                float averageBW = (avgRed + avgGreen + avgBlue) / 3.0f;

                suitableSectors.push_back({
                    startPosition[1],
                    startPosition[0],
                    length,
                    averageBW,
                    {
                        static_cast<uint8_t>(avgRed),
                        static_cast<uint8_t>(avgGreen),
                        static_cast<uint8_t>(avgBlue)
                    }
                });
            };

            for (int y = 0; y < image.rows; y++) {
                const cv::Vec3b* row = image.ptr<cv::Vec3b>(y);

                for (int x = 0; x < image.cols; x++) {
                    cv::Vec3b pixel = row[x];

                    float r = pixel[0];
                    float g = pixel[1];
                    float b = pixel[2];

                    if (length == 0) {
                        startPosition = cv::Vec2i(y, x);

                        sumRed = r;
                        sumGreen = g;
                        sumBlue = b;

                        length = 1;
                        continue;
                    }

                    float avgRed = sumRed / length;
                    float avgGreen = sumGreen / length;
                    float avgBlue = sumBlue / length;

                    float dr = r - avgRed;
                    float dg = g - avgGreen;
                    float db = b - avgBlue;

                    float distance = std::sqrt(dr * dr + dg * dg + db * db);

                    if (distance <= tolerance) {
                        sumRed += r;
                        sumGreen += g;
                        sumBlue += b;
                        length++;
                    } else {
                        finalizeSector();

                        startPosition = cv::Vec2i(y, x);

                        sumRed = r;
                        sumGreen = g;
                        sumBlue = b;

                        length = 1;
                    }
                }
            }

            finalizeSector();
            return suitableSectors;
        }
    };

    class ams3c: public AMS {
        int keyset = 0;
        std::string message;
        int checksum = 0;

    public:
        ams3c(int mode, cv::Mat& image) : AMS(image, mode) {
            this->mode = mode;
        }

        void encode(const std::string& msg) {
            message = msg;
            checksum = computeChecksum(message);
            keyset = getSmallestKeyset(message);
            int length = message.length() * 3;

            ImageSpecs specs = fullThresholdInfo(image);

            // Encode headers:
            // [BASE][BASE+3][BASE+6][BASE+3][SECTOR_INDEX][BASE+CHECKSUM][DATA...][BASE (0 offset)][BASE+CHECKSUM][BASE + messageEnd? 0: 1][BASE+3][BASE+6][BASE+3]
            // [  Start identifier headers  ][AMS sec idx ][  Checksum   ][ data  ][  0 terminator ][  Checksum   ][   continuation flag   ][ End terminator block ]
            //     1    2       3       4         5               6          ...       1                   2                    3              4        5       6

            int dataSectionLength = specs.avgPixelsPerColor - 12;
            if (dataSectionLength <= 10) {
                throw std::runtime_error("Image is too small to encode message using ams3c");
            }

            for (const sector& s: findMultipleSectors(image, dataSectionLength + 12, computeThreshold(image), std::ceil(length / 3.0))) {
                int flatStartPos = s.startX + image.cols * s.startY;
                cv::Vec3b baseColor = image.at<cv::Vec3b>(flatStartPos);

            }
        }

        ams3c initDecode() {
            return *this;
        }
    };
}


int main() {
    std::string message = "xddfgfdg!s:df!:;,sdef545";
    std::cout << "Alphabet chosen: " << getSmallestKeyset(message) << std::endl;

    cv::Mat image = cv::imread("lanterne.png");

    // ss6c::encodeSS6C(message, image);
    // std::cout << "Image created!" << std::endl;
    // ss6c::decodeSS6C(image);

    cv::cvtColor(image, image, cv::COLOR_BGR2RGB);
    ams::AMS ams = ams::AMS(image, MODE_ENCODE);
    ams.encode("0767879333");
    ams.finish();
    cv::cvtColor(image, image, cv::COLOR_RGB2BGR);

    cv::imwrite("outputAMS.png", image);

    cv::Mat encodedImage = cv::imread("outputAMS.png");
    cv::cvtColor(encodedImage, encodedImage, cv::COLOR_BGR2RGB);
    ams::AMS ams2 = ams::AMS(encodedImage, MODE_DECODE);
    std::string result = ams2.findEncodedSector();
    std::cout << "FOUND MESSAGE!!!" << std::endl;
    std::cout << result << std::endl;
    return 0;
}