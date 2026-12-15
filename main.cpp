#include <opencv2/opencv.hpp>
#include <iostream>

static char digits[] = "0123456789";
static char smallLetters[] = "abcdefghijklmnopqrstuvwxyz ";
static char bigLetters[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ ";
static char letters[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ ";
static char symbols[] = "!@#$%^&*()_+-=[]{}|;':\",./<>? ";
static char all[] = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!@#$%^&*()_+-=[]{}|;':\",./<>? ";

#define PACK(oneChannel, version, multiSector) ((version << 2) | (multiSector << 1) | oneChannel)
#define SS3C PACK(false, 3, false) // Single Sector 3 channels
#define SS6C PACK(false, 6, false) // Single Sector 6 channels

#define MS3C PACK(false,  3, true) // Multi Sector 3 channels
#define MS6C PACK(false,  6, true) // Multi Sector 6 channels
#define MS9C PACK(false,  9, true) // Multi Sector 9 channels


static char* keysets[] = {
    digits, smallLetters, bigLetters, letters, symbols, all
};
static int keysetLengths[6] = {10, 26, 26, 52, 30, 92};

static int firstIndexOf(char c, const char* list) {
    int i = 0;
    while (list[i] != '\0') {
        if (list[i] == c) {
            return i;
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


#define CONTRAST_THRESHOLD 50
static float computeThreshold(const cv::Mat& image) {
    bool seen[6][6][6] = {};
    int uniqueColors = 0;

    for (int y = 0; y < image.rows; y++) {
        const cv::Vec3b* row = image.ptr<cv::Vec3b>(y);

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

    return score;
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


int main() {
    std::string message = "Hello! This is a very stongly secured message! :D";
    std::cout << "Alphabet chosen: " << getSmallestKeyset(message) << std::endl;

    // // Create a 500x500 black image
    // cv::Mat image(500, 500, CV_8UC3, cv::Scalar(0, 0, 0));
    //
    // // Change pixel at (100, 100) to red
    // image.at<cv::Vec3b>(100, 100) = cv::Vec3b(0, 0, 255);
    //
    // // Draw a red rectangle
    // cv::rectangle(
    //     image,
    //     cv::Point(150, 150),
    //     cv::Point(350, 350),
    //     cv::Scalar(0, 0, 255),
    //     2
    // );

    cv::Mat image = cv::imread("lanterne.png");

    ss6c::encodeSS6C(message, image);
    std::cout << "Image created!" << std::endl;
    ss6c::decodeSS6C(image);

    // Save image

    return 0;
}