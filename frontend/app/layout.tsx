import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "RF Spectrum Intelligence Platform",
  description:
    "Local IQ signal analysis, modulation classification, and anomaly detection.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="h-full antialiased dark">
      <body className="min-h-full flex flex-col bg-[#0c0f14] text-[#e6edf3]">
        {children}
      </body>
    </html>
  );
}
