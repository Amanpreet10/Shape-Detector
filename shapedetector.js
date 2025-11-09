// lib/shapeDetector.js
const cv = require('opencv4nodejs'); // Requires opencv4nodejs package

/**
 * Main function to process an image and return detected shapes.
 */
async function detectShapes(imagePath) {
    const src = cv.imread(imagePath);
    const gray = src.cvtColor(cv.COLOR_BGR2GRAY);
    const blurred = gray.gaussianBlur(new cv.Size(5, 5), 0);
    const edges = blurred.canny(50, 150);
    
    // Find all external contours
    const contours = edges.findContours(cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
    
    const detectedShapes = [];

    for (const contour of contours) {
        const area = contour.contourArea();
        
        // 1. Filter out noise (e.g., area < 100)
        if (area < 100) continue; 

        // 2. Approximate the contour (epsilon is critical)
        const epsilon = 0.04 * contour.arcLength(true);
        const approx = contour.approxPolyDP(epsilon, true);
        const numVertices = approx.rows;

        // 3. Classify based on vertices and properties
        let type = classifyShape(numVertices, area, contour);

        // Calculate center for reporting
        const M = contour.moments();
        const center = {
            x: Math.round(M.m10 / M.m00),
            y: Math.round(M.m01 / M.m00),
        };

        detectedShapes.push({ type, area, center, approxVertices: numVertices });
    }

    return detectedShapes;
}

function classifyShape(numVertices, area, contour) {
    if (numVertices === 3) return 'Triangle';
    
    if (numVertices === 4) {
        // More checks needed for Square vs. Rectangle
        const rect = contour.boundingRect();
        const width = rect.width;
        const height = rect.height;
        const aspectRatio = Math.max(width, height) / Math.min(width, height);
        
        if (aspectRatio < 1.1) return 'Square'; // Allow small tolerance
        return 'Rectangle';
    }
    
    if (numVertices > 6) {
        // Check for circularity
        const circle = contour.minEnclosingCircle();
        const radius = circle.radius;
        const circleArea = Math.PI * radius * radius;
        
        // Ratio close to 1 indicates good circularity
        if (area / circleArea > 0.7) return 'Circle';
    }

    return 'Unknown'; 
}

// Export the function for use in other files
module.exports = { detectShapes };

[
    {
      type: 'Circle',
      area: 1542,
      center: { x: 120, y: 80 },
      approxVertices: 12
    },
    {
      type: 'Triangle', 
      area: 893,
      center: { x: 200, y: 150 },
      approxVertices: 3
    },
    {
      type: 'Square',
      area: 1024,
      center: { x: 300, y: 100 },
      approxVertices: 4
    },
    {
      type: 'Rectangle',
      area: 1560,
      center: { x: 320, y: 180 },
      approxVertices: 4
    }
  ]