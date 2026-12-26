import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach } from "vitest";

afterEach(() => {
  cleanup();
});

if (typeof globalThis.ResizeObserver === "undefined") {
  class ResizeObserverStub implements ResizeObserver {
    private readonly callback: ResizeObserverCallback;

    constructor(callback: ResizeObserverCallback) {
      this.callback = callback;
    }

    observe(target: Element): void {
      const rect = target.getBoundingClientRect();
      const entry: ResizeObserverEntry = {
        target,
        contentRect: rect,
        borderBoxSize: [{ blockSize: rect.height, inlineSize: rect.width }],
        contentBoxSize: [{ blockSize: rect.height, inlineSize: rect.width }],
        devicePixelContentBoxSize: [{ blockSize: rect.height, inlineSize: rect.width }],
      };
      this.callback([entry], this);
    }

    unobserve(): void {
      // No-op in jsdom tests.
    }

    disconnect(): void {
      // No-op in jsdom tests.
    }
  }
  globalThis.ResizeObserver = ResizeObserverStub;
}

// jsdom does not implement canvas 2D/WebGL2; return null silently so renderers degrade cleanly without stderr noise.
Object.defineProperty(HTMLCanvasElement.prototype, "getContext", {
  configurable: true,
  value: () => null,
});

// Provide non-zero layout dimensions for virtualized scroll containers in jsdom (`@tanstack/react-virtual`).
const rectDescriptor = Object.getOwnPropertyDescriptor(Element.prototype, "getBoundingClientRect");
Object.defineProperty(HTMLElement.prototype, "getBoundingClientRect", {
  configurable: true,
  value(this: HTMLElement): DOMRect {
    if (
      this.dataset.testid === "library-virtual-scroll" ||
      this.dataset.testid === "set-slot-strip-scroll"
    ) {
      return {
        x: 0,
        y: 0,
        top: 0,
        left: 0,
        right: 960,
        bottom: 420,
        width: 960,
        height: 420,
        toJSON: () => ({}),
      };
    }
    const orig = rectDescriptor?.value as ((this: Element) => DOMRect) | undefined;
    if (orig !== undefined) {
      return orig.call(this);
    }
    return {
      x: 0,
      y: 0,
      top: 0,
      left: 0,
      right: 0,
      bottom: 0,
      width: 0,
      height: 0,
      toJSON: () => ({}),
    };
  },
});

Object.defineProperty(HTMLElement.prototype, "clientHeight", {
  configurable: true,
  get(this: HTMLElement): number {
    return this.dataset.testid === "library-virtual-scroll" ? 420 : 0;
  },
});

Object.defineProperty(HTMLElement.prototype, "clientWidth", {
  configurable: true,
  get(this: HTMLElement): number {
    return this.dataset.testid === "library-virtual-scroll" ||
      this.dataset.testid === "set-slot-strip-scroll"
      ? 960
      : 0;
  },
});

Object.defineProperty(HTMLElement.prototype, "offsetHeight", {
  configurable: true,
  get(this: HTMLElement): number {
    return this.dataset.testid === "library-virtual-scroll" ? 420 : 0;
  },
});

Object.defineProperty(HTMLElement.prototype, "offsetWidth", {
  configurable: true,
  get(this: HTMLElement): number {
    return this.dataset.testid === "library-virtual-scroll" ||
      this.dataset.testid === "set-slot-strip-scroll"
      ? 960
      : 0;
  },
});
