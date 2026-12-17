import type { Metadata } from "next";
import { Libre_Franklin, Newsreader, Source_Serif_4 } from "next/font/google";
import "./globals.css";
import { ConversationProvider } from "@/components/ask/ConversationProvider";
import { themeInitScript } from "@/lib/theme";

const display = Newsreader({
  subsets: ["latin"],
  variable: "--nf-display",
  axes: ["opsz"],
  style: ["normal", "italic"],
});
const body = Source_Serif_4({
  subsets: ["latin"],
  variable: "--nf-body",
  axes: ["opsz"],
  style: ["normal", "italic"],
});
const label = Libre_Franklin({ subsets: ["latin"], variable: "--nf-label" });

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
    <html
      lang="en"
      className={`${display.variable} ${body.variable} ${label.variable}`}
      suppressHydrationWarning
    >
      <head>
        {/* Sets the day or night edition before first paint to avoid a flash. */}
        <script dangerouslySetInnerHTML={{ __html: themeInitScript }} />
      </head>
      <body>
        <ConversationProvider>{children}</ConversationProvider>
      </body>
    </html>
  );
}
