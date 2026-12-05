const EMAIL_REGEX = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

export const MAX_UPLOAD_SIZE_MB = 10;
export const MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024;
export const ACCEPTED_IMAGE_MIME_TYPES = new Set(["image/png", "image/jpeg"]);
export const ACCEPTED_IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg"];

export function validateLoginForm({ email, password }) {
  const errors = {};
  const trimmedEmail = (email || "").trim();
  if (!trimmedEmail) {
    errors.email = "Email address is required.";
  } else if (!EMAIL_REGEX.test(trimmedEmail)) {
    errors.email = "Enter a valid email address.";
  }
  if (!password) {
    errors.password = "Password is required.";
  }
  return errors;
}

export function validateRegistrationForm({ fullName, email, password, confirmPassword }) {
  const errors = {};
  const normalizedName = (fullName || "").trim().replace(/\s+/g, " ");
  const trimmedEmail = (email || "").trim();

  if (normalizedName.length < 2) {
    errors.fullName = "Full name must be at least 2 characters.";
  } else if (normalizedName.length > 255) {
    errors.fullName = "Full name must be 255 characters or fewer.";
  }

  if (!trimmedEmail) {
    errors.email = "Email address is required.";
  } else if (!EMAIL_REGEX.test(trimmedEmail)) {
    errors.email = "Enter a valid email address.";
  }

  if (!password) {
    errors.password = "Password is required.";
  } else if (password.length < 8) {
    errors.password = "Password must be at least 8 characters long.";
  } else if (password.length > 128) {
    errors.password = "Password must be 128 characters or fewer.";
  } else if (!/[a-zA-Z]/.test(password) || !/\d/.test(password)) {
    errors.password = "Password must contain at least one letter and one digit.";
  }

  if (!confirmPassword) {
    errors.confirmPassword = "Confirm your password.";
  } else if (password !== confirmPassword) {
    errors.confirmPassword = "Passwords do not match.";
  }

  return errors;
}

export function validateXrayFile(file) {
  if (!file) {
    return "Select a chest X-ray image (PNG, JPG, or JPEG) to continue.";
  }
  if (file.size <= 0) {
    return "The selected file is empty.";
  }
  if (file.size > MAX_UPLOAD_SIZE_BYTES) {
    return `File exceeds the ${MAX_UPLOAD_SIZE_MB} MB upload limit.`;
  }

  const lowerName = (file.name || "").toLowerCase();
  const hasAllowedExt = ACCEPTED_IMAGE_EXTENSIONS.some((ext) => lowerName.endsWith(ext));
  const hasAllowedMime = !file.type || ACCEPTED_IMAGE_MIME_TYPES.has(file.type.toLowerCase());

  if (!hasAllowedExt || !hasAllowedMime) {
    return "Unsupported file format. Only PNG, JPG, and JPEG images are accepted.";
  }

  return null;
}
