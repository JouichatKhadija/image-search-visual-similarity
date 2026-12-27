export const MODES = {
  color: {
    label: "Color",
    hint: "Compares the color distribution",
    runs: ["color"],
  },
  shape: {
    label: "Shape",
    hint: "Compares the contour of the main object",
    runs: ["shape"],
  },
  compare: {
    label: "Compare",
    hint: "Runs both and shows how they differ",
    runs: ["color", "shape"],
  },
};

export const EXTENSION_MODE = {
  label: "Similar category",
  hint: "Extension outside the project scope",
  runs: ["semantic"],
};

export const DESCRIPTORS = { fourier: "Fourier", hu: "Hu moments" };

export const RESULT_TITLES = {
  color: "Closest colors",
  shape: "Closest contours",
  semantic: "Same predicted category",
};

export const METHOD_NAMES = {
  bhattacharyya: "Bhattacharyya",
  intersection: "Intersection",
  correlation: "Correlation",
  chi_square: "Chi-square",
  fourier: "Fourier contour",
  hu: "Hu moments",
};

export const CONTOUR_SOURCES = {
  border_lab: "Background estimated from the borders (LAB)",
  grayscale_otsu: "Grayscale Otsu threshold",
};

export function describeMethod(mode, descriptor) {
  if (mode === "color") {
    return { descriptor: "HSV histogram, 8 × 8 × 8", metric: "Bhattacharyya distance" };
  }
  if (mode === "shape") {
    return {
      descriptor: descriptor === "hu" ? "7 Hu moments" : "32 Fourier harmonics",
      metric: "Standardized Euclidean distance",
    };
  }
  return { descriptor: "Category predicted by MobileNetV2", metric: "Cosine distance" };
}

const english = (options) => (value) => value.toLocaleString("en-US", options);

export const count = english();
export const distance = english({ minimumFractionDigits: 4, maximumFractionDigits: 4 });
export const percent = (value, digits = 1) =>
  `${(value * 100).toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits })}%`;
export const seconds = (value) =>
  `${value.toLocaleString("en-US", { minimumFractionDigits: 3, maximumFractionDigits: 3 })} s`;
export const readable = (name) => (name || "uncategorized").replaceAll("_", " ");
