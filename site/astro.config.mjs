import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

export default defineConfig({
  site: 'https://hxyulin.github.io',
  base: '/laminar',
  integrations: [
    starlight({
      title: 'Laminar',
      description:
        'Cross-Platform GPU & CPU Kernel Compiler, Schedule Recipe Engine, Graph IR, and In-Process Runtime.',
      logo: {
        light: './src/assets/laminar-logo-light.svg',
        dark: './src/assets/laminar-logo-dark.svg',
        replacesTitle: false,
      },
      favicon: '/favicon.svg',
      social: [
        {
          icon: 'github',
          label: 'GitHub',
          href: 'https://github.com/hxyulin/laminar',
        },
      ],
      customCss: ['./src/styles/custom.css'],
      expressiveCode: {
        themes: ['github-dark-default', 'github-light-default'],
        shiki: {
          langAlias: {
            lam: 'rust',
          },
        },
      },
      editLink: {
        baseUrl: 'https://github.com/hxyulin/laminar/edit/main/site/',
      },
      sidebar: [
        {
          label: 'Getting Started',
          items: [
            { label: 'Installation & Setup', slug: 'getting-started/installation' },
            { label: '5-Minute Quick Start', slug: 'getting-started/quickstart' },
          ],
        },
        {
          label: 'The .lam Language',
          items: [
            { label: 'Language Reference', slug: 'language/lam-dsl' },
            { label: 'Standard Library (stdlib/core)', slug: 'language/stdlib' },
          ],
        },
        {
          label: 'Architecture & Safety',
          items: [
            { label: 'Compiler Pipeline & BlockIr', slug: 'architecture/compiler-pipeline' },
            { label: 'Verification & 0-Spill Audit', slug: 'architecture/verification' },
            { label: 'Adding a Kernel', slug: 'architecture/adding-a-kernel' },
          ],
        },
        {
          label: 'Guides & Reference',
          items: [
            { label: 'Machine Recipes & 28 Presets', slug: 'guides/recipes' },
            { label: 'CLI Reference', slug: 'guides/cli-reference' },
            { label: 'Rust & Python Integration', slug: 'guides/python-and-rust' },
          ],
        },
        {
          label: 'Benchmarks',
          items: [
            { label: 'Hardware Benchmarks Hub', slug: 'benchmarks/overview' },
          ],
        },
      ],
    }),
  ],
});
