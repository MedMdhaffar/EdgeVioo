#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--version") {
        std::cout << "EdgeVio 0.1.0 (scaffold)\n";
        return 0;
    }
    if (argc == 1 || (argc == 2 && std::string_view(argv[1]) == "--help")) {
        std::cout << "Usage: edgevio [--help | --version]\n"
                     "Project scaffold only. Inference is pending.\n";
        return 0;
    }
    std::cerr << "Unknown arguments. Try --help.\n";
    return 2;
}
