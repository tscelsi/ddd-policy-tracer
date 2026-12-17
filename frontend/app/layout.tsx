import type { Metadata } from "next";
import "./globals.css";
import { ConversationProvider } from "@/components/ask/ConversationProvider";

export const metadata: Metadata = {
  title: "Hansard Insights",
  description: "Explore Australian parliamentary speeches, speakers, and bill references.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>
        <ConversationProvider>{children}</ConversationProvider>
      </body>
    </html>
  );
}
