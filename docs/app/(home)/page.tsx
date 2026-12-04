import type { Metadata } from 'next';
import Link from 'next/link';
import { appName, basePath, docsImageRoute, docsRoute, siteDescription, siteUrl } from '@/lib/shared';

const docsUrl = `${siteUrl}${docsRoute}`;
const docsPath = `${basePath}${docsRoute}`;

export const metadata: Metadata = {
  description: siteDescription,
  alternates: {
    canonical: docsUrl,
  },
  openGraph: {
    title: appName,
    description: siteDescription,
    url: docsUrl,
    siteName: appName,
    type: 'website',
    images: { url: `${siteUrl}${docsImageRoute}/image.png`, width: 1200, height: 630 },
  },
  twitter: {
    card: 'summary_large_image',
    images: `${siteUrl}${docsImageRoute}/image.png`,
  },
};

export default function HomePage() {
  return (
    <>
      <meta httpEquiv="refresh" content={`0;url=${docsPath}`} />
      <div className="mx-auto flex max-w-xl flex-1 flex-col justify-center gap-4 px-6 py-16">
        <h1 className="text-3xl font-bold">{appName}</h1>
        <p className="text-fd-muted-foreground">{siteDescription}</p>
        <p>
          Redirecting to{' '}
          <Link className="text-fd-primary underline" href={docsRoute}>
            Quail documentation
          </Link>
          .
        </p>
      </div>
    </>
  );
}
