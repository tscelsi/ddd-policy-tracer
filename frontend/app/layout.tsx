import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Hansard Insights",
  description: "Explore Australian parliamentary speech chunks, speakers, and bill references.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
