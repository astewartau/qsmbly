// For specs about other things than the pipeline rules: choosing a method may offer its reference
// pipeline (js/next/recommend.js). `closeOffers` waits until the workspace has asked the engine
// what the last change offers, and closes whatever it opened, changing nothing. `applyRequired`
// answers the Required change pop-ups the last change opened (an output another setting needs),
// which the engine offers before anything else.
import { expect } from '@playwright/test';

export async function closeOffers(page) {
  const modal = page.getByTestId('rec-modal');
  // Settled after each Close too: what a change offers next is asked once its view is back.
  await settled(page);
  while (await modal.count()) {
    await modal.getByRole('button', { name: 'Close' }).click();
    await settled(page);
  }
  await expect(modal).toHaveCount(0);
}

/**
 * Until the workspace has the view of the last change and has asked what it offers.
 * @param {import('@playwright/test').Page} page
 */
function settled(page) {
  return page.waitForFunction(() => {
    const { session, recommendations } = globalThis.qsmblyNext;
    return session.view.value && session.viewEdits.value === session.edits.value && recommendations.pending.value === 0;
  });
}

/**
 * Apply each Required change pop-up the last change opened, leaving any other pop-up open.
 * @param {import('@playwright/test').Page} page
 */
export async function applyRequired(page) {
  await settled(page);
  const required = page.getByTestId('rec-modal').filter({ has: page.getByRole('heading', { name: /requires a change$/ }) });
  while (await required.count()) {
    await required.getByRole('button', { name: /^Apply/ }).click();
    await settled(page);
  }
}
