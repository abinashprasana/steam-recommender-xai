import '@fontsource-variable/national-park/index.css';
import '@fontsource-variable/atkinson-hyperlegible-next/index.css';
import './styles/site.css';

import { brandLockup, installFavicon } from './brand/logo';
import { mountMapPage } from './app/map-page';

installFavicon();
document.getElementById('nav-brand')!.innerHTML = brandLockup();
void mountMapPage(document.getElementById('app')!);
