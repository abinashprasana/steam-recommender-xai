import type { Page } from '../main';
import { h } from './dom';

/** An address that leads nowhere. */
export async function mountLost(host: HTMLElement): Promise<Page> {
  host.replaceChildren(h('article', { class: 'evidence' }, h('header', { class: 'evidence__head' },
    h('div', {}, h('h1', {}, 'There is nothing here but fog'),
      h('p', {}, 'That address does not lead anywhere. The map is back the way you came.'),
      h('p', { class: 'after__more' }, h('a', { href: '/', 'data-route': true }, 'Go to the map'))),
    h('img', { src: '/prints/signpost.webp', alt: '', width: 960, height: 720 }))));
  return { destroy() {} };
}
