// Pan and zoom per map image, kept across steps so the map stays where the
// user left it.

export interface View {
  x: number; // screen offset of the image's top-left corner
  y: number;
  s: number; // screen pixels per map pixel
}

const views = new Map<string, View>();

export function savedView(src: string): View | undefined {
  return views.get(src);
}

export function saveView(src: string, v: View): void {
  views.set(src, v);
}
