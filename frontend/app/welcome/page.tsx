"use client";

import { useRouter } from "next/navigation";
import { useCallback } from "react";
import { BrandIntro } from "@/components/common/BrandIntro";

export default function WelcomeTransitionPage() {
  const router = useRouter();
  const handleComplete = useCallback(() => {
    router.replace("/dashboard");
  }, [router]);

  return (
    <BrandIntro
      subtitle="Authenticated · Loading Spectrum Intelligence Dashboard..."
      durationMs={2200}
      onComplete={handleComplete}
    />
  );
}
