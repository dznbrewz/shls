// SHLS — error types thrown by the manifest validator.

export class ShlsValidationError extends Error {
  readonly path: string;
  readonly observed?: unknown;

  constructor(path: string, message: string, observed?: unknown) {
    super(`SHLS validation failed at ${path}: ${message}`);
    this.name = 'ShlsValidationError';
    this.path = path;
    this.observed = observed;
  }
}

export class ShlsVersionError extends Error {
  readonly version: string;
  readonly supported_major: string;

  constructor(version: string, supported_major: string) {
    super(
      `SHLS version ${version} not supported (this decoder accepts ${supported_major}.x)`,
    );
    this.name = 'ShlsVersionError';
    this.version = version;
    this.supported_major = supported_major;
  }
}
