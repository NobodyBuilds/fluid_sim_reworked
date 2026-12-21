#include <D:\glm-1.0.2\glm\gtc\type_ptr.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/glm.hpp>
inline const unsigned int screenWidth = 1800;
inline const unsigned int screenHeight = 900;

struct View
{
    float cx = screenWidth * 0.5f;
    float cz = screenHeight * 0.5f;
    float height = (float)screenHeight;
    float aspect = (float)screenWidth / (float)screenHeight;
    float zoom = 1.0f;
    float width() const { return height * aspect; }
} view;

struct Camera
{
    glm::vec3 position = glm::vec3(0.0f, 75.0f, 200.0f); 
    glm::vec3 forward;
    glm::vec3 right;
    glm::vec3 up;

    float yaw = -90.0f;    // diagonal
    float pitch = -15.0f; // looking down
    float fov = 70.0f;
};


Camera camera;
inline bool firstMouse = true;
inline double lastMouseX = 0, lastMouseY = 0;
inline bool cameraRotating = false;

inline float mouseSensitivity = 0.15f;
inline float scrollSensitivity = 2.0f;

inline bool mouseMassActive = false;
inline int mouseMassIndex = -1; 
