import { RootProvider } from 'fumadocs-ui/provider/next';
import type { Metadata } from 'next';
import './global.css';
import { Inter, Lora, IBM_Plex_Mono } from 'next/font/google';
import { appName, siteDescription, siteUrl } from '@/lib/shared';

const sans = Inter({
  subsets: ['latin'],
  variable: '--font-quail-sans',
  weight: ['400', '500', '600'],
});

const serif = Lora({
  subsets: ['latin'],
  variable: '--font-quail-serif',
  weight: ['600', '700'],
});

const mono = IBM_Plex_Mono({
  subsets: ['latin'],
  variable: '--font-quail-mono',
  weight: ['400', '500'],
});

export const metadata: Metadata = {
  metadataBase: new URL(siteUrl),
  title: { default: appName, template: `%s | ${appName}` },
  description: siteDescription,
  openGraph: { siteName: appName, type: 'website' },
  twitter: { card: 'summary_large_image' },
};

export default function Layout({ children }: LayoutProps<'/'>) {
  return (
    <html
      lang="en"
      className={`${sans.variable} ${serif.variable} ${mono.variable}`}
      suppressHydrationWarning
    >
      <body className="flex flex-col min-h-screen">
        <RootProvider>{children}</RootProvider>
      </body>
    </html>
  );
}
