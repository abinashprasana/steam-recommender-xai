/** Small drawn marks. Static markup only; nothing from the network goes through here. */
const svg = (size: string, body: string) => {
  const t = document.createElement('template');
  t.innerHTML = `<svg viewBox="${size}" aria-hidden="true" focusable="false">${body}</svg>`;
  return t.content.firstElementChild as SVGElement;
};
const line = (d: string) => `<path d="${d}" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>`;

export const icon = {
  closer: () => svg('0 0 24 24', line('M12 5v14M5 12h14')),
  further: () => svg('0 0 24 24', line('M5 12h14')),
  pause: () => svg('0 0 24 24', line('M9 6v12M15 6v12')),
  play: () => svg('0 0 24 24', '<path d="M8 5.5v13l11-6.500z" fill="currentColor"/>'),
  find: () => svg('0 0 24 24', '<path d="M12 21.500 4.500 6.500h15z" fill="var(--signal)" stroke="currentColor" stroke-width="1.800" stroke-linejoin="round"/>'),
  flame: () => svg('0 0 24 24', '<path d="M12 2c1.400 5 7 7 7 12.500A7 7 0 0 1 12 21.500a7 7 0 0 1-7-7C5 11 8 9.500 8.500 6.500c2 1 2.500 2.300 2.700 3.700C12.500 7.700 12.800 5 12 2z" fill="var(--signal)" stroke="currentColor" stroke-width="1.600"/>'),
  link: () => svg('0 0 24 24', line('M10 14a4 4 0 0 0 6 .5l3-3a4 4 0 0 0-5.700-5.700l-1.200 1.200M14 10a4 4 0 0 0-6-.5l-3 3a4 4 0 0 0 5.700 5.700l1.200-1.200')),
  /** Compass rose: the north needle is filled, so a turned map reads at a glance. */
  compass: () => svg('0 0 24 24', '<path d="M12 1.500 15.200 12H8.800z" fill="var(--signal)" stroke="currentColor" stroke-width="1.200"/><path d="M12 22.500 8.800 12h6.400z" fill="var(--snow)" stroke="currentColor" stroke-width="1.200"/>'),
};

export const key = {
  mountain: () => svg('0 0 34 26', '<path d="M2 25 14 3l5 9 3-4 10 17z" fill="#8593a1" stroke="currentColor" stroke-width="1.600" stroke-linejoin="round"/><path d="M14 3 9.500 11.500l3-1 2 2 2.600-3.600zM22 8l-2.400 3.300 2.400 1.400 2-1.200z" fill="var(--snow)" stroke="currentColor" stroke-width="1"/>'),
  land: () => svg('0 0 34 26', '<path d="M9 8 2 12v7l7 4 7-4v-7z" fill="#6c9b7b" stroke="currentColor" stroke-width="1.600"/><path d="M25 3 18 7v12l7 4 7-4V7z" fill="#b98a6c" stroke="currentColor" stroke-width="1.600"/>'),
  beacon: () => svg('0 0 34 26', '<path d="M17 1c1 4 5 5.500 5 9.500A5 5 0 0 1 17 15a5 5 0 0 1-5-4.500C12 8 14 6.500 14.500 4.500 16 5 16.200 6 16.300 7 17.200 5 17.500 3 17 1z" fill="var(--signal)" stroke="currentColor" stroke-width="1.400"/><path d="M11 25l5-9m7 9-5-9m-6 0h10" stroke="currentColor" stroke-width="1.800" fill="none"/>'),
  beam: () => svg('0 0 34 26', '<path d="M2 21Q17 1 32 15" stroke="currentColor" stroke-width="7" fill="none"/><path d="M2 21Q17 1 32 15" stroke="var(--sun)" stroke-width="4.600" fill="none"/><path d="M2 21Q17 1 32 15" stroke="var(--signal)" stroke-width="1.800" stroke-dasharray="4 2.500" fill="none"/>'),
};
