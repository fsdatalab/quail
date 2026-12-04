import { getPageImageUrl, getPageMarkdownUrl, source } from '@/lib/source';
import {
  DocsBody,
  DocsDescription,
  DocsPage,
  DocsTitle,
  MarkdownCopyButton,
  ViewOptionsPopover,
} from 'fumadocs-ui/layouts/docs/page';
import { notFound } from 'next/navigation';
import { getMDXComponents } from '@/components/mdx';
import type { Metadata } from 'next';
import { createRelativeLink } from 'fumadocs-ui/mdx';
import { appName, gitConfig, siteDescription, siteUrl } from '@/lib/shared';

export default async function Page(props: PageProps<'/docs/[[...slug]]'>) {
  const params = await props.params;
  const page = source.getPage(params.slug);
  if (!page) notFound();

  const MDX = page.data.body;
  const markdownUrl = getPageMarkdownUrl(page).url;

  return (
    <DocsPage
      toc={page.data.toc}
      full={page.data.full}
      breadcrumb={{ className: 'quail-breadcrumb' }}
      footer={{ className: 'quail-page-footer' }}
    >
      {page.slugs.length > 0 && (
      <header className="quail-page-header">
        <div className="quail-title-row">
          <DocsTitle>{page.data.title}</DocsTitle>
          <div className="quail-page-actions">
            <MarkdownCopyButton markdownUrl={markdownUrl} />
            <ViewOptionsPopover
              markdownUrl={markdownUrl}
              githubUrl={`https://github.com/${gitConfig.user}/${gitConfig.repo}/blob/${gitConfig.branch}/docs/content/docs/${page.path}`}
            />
          </div>
        </div>
        <DocsDescription>{page.data.description}</DocsDescription>
      </header>
      )}
      <DocsBody className="quail-prose">
        <MDX
          components={getMDXComponents({
            // this allows you to link to other pages with relative file paths
            a: createRelativeLink(source, page),
          })}
        />
      </DocsBody>
    </DocsPage>
  );
}

export async function generateStaticParams() {
  return source.generateParams();
}

export async function generateMetadata(props: PageProps<'/docs/[[...slug]]'>): Promise<Metadata> {
  const params = await props.params;
  const page = source.getPage(params.slug);
  if (!page) notFound();

  const url = `${siteUrl}${page.url}`;
  const description =
    page.data.description ?? (page.slugs.length === 0 ? siteDescription : undefined);

  return {
    title: page.data.title,
    description,
    alternates: {
      canonical: url,
    },
    openGraph: {
      title: page.data.title,
      description,
      url,
      siteName: appName,
      images: { url: getPageImageUrl(page).url, width: 1200, height: 630 },
    },
    twitter: {
      card: 'summary_large_image',
      images: getPageImageUrl(page).url,
    },
  };
}
