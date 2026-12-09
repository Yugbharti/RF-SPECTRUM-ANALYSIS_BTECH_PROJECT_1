"use client";

import { useEffect, useState } from "react";
import { BrandLogo } from "@/components/common/BrandLogo";
import StrokeText from "@/components/common/StrokeText";

interface BrandIntroProps {
  subtitle?: string;
  durationMs?: number;
  onComplete: () => void;
}

export function BrandIntro({
  subtitle = "Initializing RF Workbench...",
  durationMs = 2200,
  onComplete,
}: BrandIntroProps) {
  const [fading, setFading] = useState(false);

  useEffect(() => {
    const fadeTimer = setTimeout(
      () => setFading(true),
      Math.max(400, durationMs - 350),
    );
    const doneTimer = setTimeout(onComplete, durationMs);
    return () => {
      clearTimeout(fadeTimer);
      clearTimeout(doneTimer);
    };
  }, [durationMs, onComplete]);

  return (
    <div
      className={`fixed inset-0 z-50 bg-[#0B0E14] flex flex-col items-center justify-center px-6 transition-opacity duration-300 ${
        fading ? "opacity-0 pointer-events-none" : "opacity-100"
      }`}
      role="status"
      aria-label="RF Spectrum Intelligence"
    >
      <div className="relative z-10 flex flex-col items-center text-center max-w-2xl w-full space-y-5">
        <BrandLogo className="h-14 w-auto text-[#2DD4BF] drop-shadow-[0_0_24px_rgba(45,212,191,0.45)]" />

        <div className="w-full max-w-xl">
          <StrokeText
            text="RF Spectrum"
            strokeColor="#FFFFFF"
            fillColor="#E6EDF3"
            strokeWidth={1.6}
            drawDuration={1.15}
            fillDelay={0.1}
            stagger={0.04}
            fillMode="wipe"
            wipeFrom="left"
            fontSize={72}
            fontWeight={800}
            letterSpacing={-2}
            shadow={true}
            shadowColor="#2DD4BF"
          />
        </div>

        <p className="text-xs font-mono uppercase tracking-[0.22em] text-[#8B949E]">
          {subtitle}
        </p>
      </div>
    </div>
  );
}
