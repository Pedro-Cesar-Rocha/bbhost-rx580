// DualSense: the controller's own features put to the hunt. Bloodborne asks a
// DualShock 4 for its vibration and its touchpad's press and for nothing else -
// no light bar colour, no motion, no speaker sound (its two audio ports are the
// TV's) - so everything here is new, and the game's own vibration and touchpad
// stay as they are.
//
//   [dualsense]
//   light_bar = "health"      # health | blood | custom | off
//   light_red = 160 ...       # the custom colour
//   brightness = 100          # % of the light bar's
//   low_health_pulse = true   # the light beats like a heart under 30% health
//   triggers = true           # the adaptive triggers
//   l2_effect = "gun"         # gun | resistance | off: L2 (the firearm) clicks like a trigger
//   r2_effect = "stamina"     # stamina | resistance | off: R2 (the strong attack) stiffens out of stamina
//   trigger_strength = 6      # 1..8
//   player_leds = "stamina"   # stamina | health | off: the five lights under the touchpad as a bar
//   mute_led = "gyro"         # gyro | low_health | off
//   mute_button = "gyro"      # gyro | hud | none: the mute button toggles the gyroscope or the HUD
//   gyro = true               # the gyroscope turns the camera (on top of the right stick)
//   gyro_sensitivity = 1.5    # the camera's degrees for each of the controller's
//   gyro_axis = "yaw"         # yaw | roll | yaw+roll: what turns left and right
//   gyro_invert_x = false
//   gyro_invert_y = false
//   gyro_touch_pause = true   # a finger on the touchpad holds the camera, to bring the controller back
//   gyro_deadzone = 1.5       # degrees a second eased to nothing (a resting hand's tremor)
//   rumble = 100              # % of the game's vibration
//   battery_warning = true    # a message at 20%, 10% and 5% of the battery
//
// The game's state comes from the plugin API (the local player's hp, max_hp,
// stamina and max_stamina; the world's loads, cutscenes and menus), the
// controller's outputs go through pad_output, pad_gyro and pad_info (API 31).
// A DualShock 4 takes the light bar and the gyroscope; the triggers, the five
// lights and the mute light are a DualSense's alone. Not used: the microphone
// and the speaker.
//
// The triggers' effects are the DualSense's own modes (as its output report
// takes them, the encodings worked out by the community - Nielk1's
// TriggerEffectGenerator): 0x05 loose, 0x21 feedback (a resistance per tenth
// of the travel), 0x25 weapon (a resistance between two tenths that gives
// way, a gun's trigger).
#include "bbhost_plugin.h"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" BB_PLUGIN_EXPORT const BbPluginInfo bb_plugin_info = {
    BB_PLUGIN_API_VERSION,
    BB_PLUGIN_LIVE_SWITCH,
    "dualsense",
    "DualSense",
    "1.0.0",
    "bbhost",
    "The DualSense's own features in the hunt: the light bar shows your health and beats when it is low, the "
    "adaptive triggers click on the firearm and stiffen without stamina, the lights under the touchpad are a "
    "stamina bar, the gyroscope turns the camera (the mute button switches it), and a warning as the battery runs "
    "down. A DualShock 4 gets the light bar and the gyroscope.",
};

#define LIVE(t) ((t) | BB_OPT_LIVE)
extern "C" BB_PLUGIN_EXPORT const BbOption bb_plugin_options[] = {
    {BB_OPT_HEADING, "h_light", "Light bar", "The light on the controller's front.", nullptr, 0, 0, nullptr},
    {LIVE(BB_OPT_CHOICE), "light_bar", "Light bar",
     "Health: green to red with your health. Blood: a deep red. Custom: your colour below. Off: dark.", "health", 0,
     0, "health|blood|custom|off"},
    {LIVE(BB_OPT_INT) | BB_OPT_WHEN, "light_red", "Red", "The custom colour's red.", "160", 0, 255, "light_bar=custom"},
    {LIVE(BB_OPT_INT) | BB_OPT_WHEN, "light_green", "Green", "The custom colour's green.", "0", 0, 255,
     "light_bar=custom"},
    {LIVE(BB_OPT_INT) | BB_OPT_WHEN, "light_blue", "Blue", "The custom colour's blue.", "20", 0, 255, "light_bar=custom"},
    {LIVE(BB_OPT_INT), "brightness", "Brightness (%)", "How bright the light bar is.", "100", 5, 100, nullptr},
    {LIVE(BB_OPT_BOOL), "low_health_pulse", "Heartbeat at low health",
     "Under 30% health the light beats, faster as it falls.", "true", 0, 0, nullptr},

    {BB_OPT_HEADING, "h_triggers", "Adaptive triggers", "A DualSense's L2 and R2 push back.", nullptr, 0, 0, nullptr},
    {LIVE(BB_OPT_BOOL), "triggers", "Adaptive triggers", "Off: both triggers loose, as a DualShock 4's.", "true", 0, 0,
     nullptr},
    {LIVE(BB_OPT_CHOICE), "l2_effect", "L2 (firearm)",
     "Gun: a resistance that gives way like a trigger's. Resistance: a steady one. Off: loose.", "gun", 0, 0,
     "gun|resistance|off"},
    {LIVE(BB_OPT_CHOICE), "r2_effect", "R2 (strong attack)",
     "Stamina: light, and stiff while you are out of stamina. Resistance: a steady one. Off: loose.", "stamina", 0, 0,
     "stamina|resistance|off"},
    {LIVE(BB_OPT_INT), "trigger_strength", "Trigger strength", "How hard the triggers push back.", "6", 1, 8, nullptr},

    {BB_OPT_HEADING, "h_lights", "Lights and buttons", nullptr, nullptr, 0, 0, nullptr},
    {LIVE(BB_OPT_CHOICE), "player_leds", "Lights under the touchpad",
     "The five lights as a bar of your stamina or health. Off: the first player's light.", "stamina", 0, 0,
     "stamina|health|off"},
    {LIVE(BB_OPT_CHOICE), "mute_button", "Mute button",
     "What the mute button does: the gyroscope on and off, or the HUD hidden and shown.", "gyro", 0, 0,
     "gyro|hud|none"},
    {LIVE(BB_OPT_CHOICE), "mute_led", "Mute light",
     "Gyro: lit while the gyroscope turns the camera. Low health: beats under 30%. Off: dark.", "gyro", 0, 0,
     "gyro|low_health|off"},

    {BB_OPT_HEADING, "h_gyro", "Gyroscope", "Turning the controller turns the camera, on top of the right stick.",
     nullptr, 0, 0, nullptr},
    {LIVE(BB_OPT_BOOL), "gyro", "Gyro camera", "The gyroscope turns the camera (never in a menu or locked on).", "true",
     0, 0, nullptr},
    {LIVE(BB_OPT_FLOAT), "gyro_sensitivity", "Gyro sensitivity",
     "The camera's degrees for each degree the controller turns.", "1.5", 0.25, 6.0, nullptr},
    {LIVE(BB_OPT_CHOICE), "gyro_axis", "Gyro left and right",
     "Yaw: turn the controller like a wheel lying flat. Roll: tilt it. Both: either.", "yaw", 0, 0,
     "yaw|roll|yaw+roll"},
    {LIVE(BB_OPT_BOOL), "gyro_invert_x", "Reverse gyro X-axis", "Left and right reversed.", "false", 0, 0, nullptr},
    {LIVE(BB_OPT_BOOL), "gyro_invert_y", "Reverse gyro Y-axis", "Up and down reversed.", "false", 0, 0, nullptr},
    {LIVE(BB_OPT_BOOL), "gyro_touch_pause", "Touchpad holds the gyro",
     "A finger resting on the touchpad holds the camera, so you can bring the controller back.", "true", 0, 0,
     nullptr},
    {LIVE(BB_OPT_FLOAT), "gyro_deadzone", "Gyro dead zone",
     "Degrees a second under which a turn is eased away (a resting hand's tremor).", "1.5", 0.0, 8.0, nullptr},

    {BB_OPT_HEADING, "h_other", "Vibration and battery", nullptr, nullptr, 0, 0, nullptr},
    {LIVE(BB_OPT_INT), "rumble", "Vibration (%)", "The game's own vibration, stronger or weaker.", "100", 0, 200,
     nullptr},
    {LIVE(BB_OPT_BOOL), "battery_warning", "Battery warning", "A message at 20%, 10% and 5% of the battery.", "true", 0,
     0, nullptr},
    {0, nullptr, nullptr, nullptr, nullptr, 0, 0, nullptr}};

namespace {

const BbHostApi* api = nullptr;

bool has_field(std::size_t offset) { return api->size >= offset + sizeof(void*); }

// ---- settings ----------------------------------------------------------------

struct Settings {
    bool on = true;
    int light_bar = 0;  // 0 health, 1 blood, 2 custom, 3 off
    int red = 160, green = 0, blue = 20;
    int brightness = 100;
    bool pulse = true;
    bool triggers = true;
    int l2 = 0;  // 0 gun, 1 resistance, 2 off
    int r2 = 0;  // 0 stamina, 1 resistance, 2 off
    int strength = 6;
    int player_leds = 0;  // 0 stamina, 1 health, 2 off
    int mute_button = 0;  // 0 gyro, 1 hud, 2 none
    int mute_led = 0;     // 0 gyro, 1 low health, 2 off
    bool gyro = true;
    float gyro_sens = 1.5f;
    int gyro_axis = 0;  // 0 yaw, 1 roll, 2 both
    bool gyro_invert_x = false, gyro_invert_y = false, gyro_touch_pause = true;
    float gyro_deadzone = 1.5f;
    int rumble = 100;
    bool battery_warning = true;
} s;

const char* cfg(const char* key) {
    char full[64];
    std::snprintf(full, sizeof(full), "dualsense.%s", key);
    const char* v = api->config(full);
    return v && *v ? v : nullptr;
}
bool flag(const char* key, bool fallback) {
    const char* v = cfg(key);
    return v ? (std::strcmp(v, "true") == 0 || std::strcmp(v, "1") == 0) : fallback;
}
double number(const char* key, double fallback, double lo, double hi) {
    const char* v = cfg(key);
    double d = v ? std::strtod(v, nullptr) : fallback;
    if (!(d == d)) d = fallback;
    return d < lo ? lo : d > hi ? hi : d;
}
int choice(const char* key, const char* const* names, int n, int fallback) {
    const char* v = cfg(key);
    if (!v) return fallback;
    for (int i = 0; i < n; ++i)
        if (std::strcmp(v, names[i]) == 0) return i;
    return fallback;
}

void read_options() {
    const char* on = api->config("plugins.dualsense");
    s.on = !(on && (std::strcmp(on, "false") == 0 || std::strcmp(on, "0") == 0));
    static const char* const light[] = {"health", "blood", "custom", "off"};
    static const char* const l2[] = {"gun", "resistance", "off"};
    static const char* const r2[] = {"stamina", "resistance", "off"};
    static const char* const leds[] = {"stamina", "health", "off"};
    static const char* const mute[] = {"gyro", "hud", "none"};
    static const char* const mute_led[] = {"gyro", "low_health", "off"};
    static const char* const axis[] = {"yaw", "roll", "yaw+roll"};
    s.light_bar = choice("light_bar", light, 4, 0);
    s.red = static_cast<int>(number("light_red", 160, 0, 255));
    s.green = static_cast<int>(number("light_green", 0, 0, 255));
    s.blue = static_cast<int>(number("light_blue", 20, 0, 255));
    s.brightness = static_cast<int>(number("brightness", 100, 5, 100));
    s.pulse = flag("low_health_pulse", true);
    s.triggers = flag("triggers", true);
    s.l2 = choice("l2_effect", l2, 3, 0);
    s.r2 = choice("r2_effect", r2, 3, 0);
    s.strength = static_cast<int>(number("trigger_strength", 6, 1, 8));
    s.player_leds = choice("player_leds", leds, 3, 0);
    s.mute_button = choice("mute_button", mute, 3, 0);
    s.mute_led = choice("mute_led", mute_led, 3, 0);
    s.gyro = flag("gyro", true);
    s.gyro_sens = static_cast<float>(number("gyro_sensitivity", 1.5, 0.25, 6.0));
    s.gyro_axis = choice("gyro_axis", axis, 3, 0);
    s.gyro_invert_x = flag("gyro_invert_x", false);
    s.gyro_invert_y = flag("gyro_invert_y", false);
    s.gyro_touch_pause = flag("gyro_touch_pause", true);
    s.gyro_deadzone = static_cast<float>(number("gyro_deadzone", 1.5, 0.0, 8.0));
    s.rumble = static_cast<int>(number("rumble", 100, 0, 200));
    s.battery_warning = flag("battery_warning", true);
}

// ---- trigger effects ---------------------------------------------------------

// Loose: no resistance.
void trigger_off(std::uint8_t* t) {
    std::memset(t, 0, 11);
    t[0] = 0x05;
}
// Feedback: a resistance of `strength` (1..8) from tenth `from` (0..9) of the
// travel to its end.
void trigger_feedback(std::uint8_t* t, int from, int strength) {
    std::memset(t, 0, 11);
    if (from < 0) from = 0;
    if (from > 9) from = 9;
    const std::uint32_t force = static_cast<std::uint32_t>((strength - 1) & 7);
    std::uint32_t zones = 0, forces = 0;
    for (int i = from; i < 10; ++i) {
        zones |= 1u << i;
        forces |= force << (3 * i);
    }
    t[0] = 0x21;
    t[1] = static_cast<std::uint8_t>(zones);
    t[2] = static_cast<std::uint8_t>(zones >> 8);
    for (int i = 0; i < 4; ++i) t[3 + i] = static_cast<std::uint8_t>(forces >> (8 * i));
}
// Weapon: a resistance of `strength` (1..8) from tenth `start` (2..7) that
// gives way at tenth `end` (start+1..8), a gun's trigger.
void trigger_weapon(std::uint8_t* t, int start, int end, int strength) {
    std::memset(t, 0, 11);
    const std::uint32_t zones = (1u << start) | (1u << end);
    t[0] = 0x25;
    t[1] = static_cast<std::uint8_t>(zones);
    t[2] = static_cast<std::uint8_t>(zones >> 8);
    t[3] = static_cast<std::uint8_t>((strength - 1) & 7);
}

// ---- the frame -----------------------------------------------------------------

using Clock = std::chrono::steady_clock;
const Clock::time_point g_start = Clock::now();
float seconds() { return std::chrono::duration<float>(Clock::now() - g_start).count(); }

bool g_gyro_toggle = true;    // the mute button's switch of the gyroscope
bool g_hud_hidden = false;    // the mute button's switch of the HUD
std::uint32_t g_mute_seen = 0;
bool g_mute_seen_set = false;
int g_battery_said = 101;     // the last threshold warned about
BbPadGyro g_gyro_sent{};
bool g_gyro_sent_set = false;
BbPadOutput g_out_sent{};
bool g_out_sent_set = false;
bool g_was_on = false;

void hsv(float h, float v, int rgb[3]) {
    // h in 0..1 of red to green (0 red, 1/3 green), saturation full
    const float hh = h * 6.0f;
    const int i = static_cast<int>(hh) % 6;
    const float f = hh - std::floor(hh);
    const float p = 0.0f, q = v * (1.0f - f), t = v * f;
    float r = 0, g = 0, b = 0;
    switch (i) {
        case 0: r = v, g = t, b = p; break;
        case 1: r = q, g = v, b = p; break;
        case 2: r = p, g = v, b = t; break;
        case 3: r = p, g = q, b = v; break;
        case 4: r = t, g = p, b = v; break;
        default: r = v, g = p, b = q; break;
    }
    rgb[0] = static_cast<int>(r * 255.0f);
    rgb[1] = static_cast<int>(g * 255.0f);
    rgb[2] = static_cast<int>(b * 255.0f);
}

std::uint8_t bar(float fraction) {
    if (!(fraction > 0.0f)) return 0;
    int n = static_cast<int>(std::ceil(fraction * 5.0f - 0.001f));
    if (n < 1) n = 1;
    if (n > 5) n = 5;
    return static_cast<std::uint8_t>((1u << n) - 1u);
}

// A heartbeat under 30% health: 0.35..1 of the light, beating faster as health
// falls (once a second at 30%, twice and a half at none) - two beats close
// together, then a rest, as a heart's.
float heartbeat(float health) {
    const float rate = 1.0f + (0.3f - health) / 0.3f * 1.5f;
    const float phase = std::fmod(seconds() * rate, 1.0f);
    const float beat = std::exp(-std::pow((phase - 0.08f) / 0.05f, 2.0f)) +
                       0.6f * std::exp(-std::pow((phase - 0.30f) / 0.05f, 2.0f));
    return 0.35f + 0.65f * (beat > 1.0f ? 1.0f : beat);
}

void give_back() {
    if (g_out_sent_set) api->pad_output("dualsense", nullptr);
    if (g_gyro_sent_set) api->pad_gyro("dualsense", nullptr);
    if (g_hud_hidden) api->hud_hide("dualsense", 0);
    g_out_sent_set = g_gyro_sent_set = g_hud_hidden = false;
}

void on_frame(void*) {
    if (!s.on) {
        if (g_was_on) give_back();
        g_was_on = false;
        return;
    }
    g_was_on = true;
    BbPadInfo info{};
    info.size = sizeof(info);
    if (api->pad_info(&info) != 0 || info.kind == BB_PAD_KIND_NONE || info.kind == BB_PAD_KIND_OTHER) return;

    // The mute button: a press since the last frame.
    if (!g_mute_seen_set) {
        g_mute_seen = info.mute_presses;
        g_mute_seen_set = true;
    }
    if (info.mute_presses != g_mute_seen) {
        g_mute_seen = info.mute_presses;
        if (s.mute_button == 0) {
            g_gyro_toggle = !g_gyro_toggle;
            api->show_message(g_gyro_toggle ? "Gyro camera on" : "Gyro camera off", 1.5f);
        } else if (s.mute_button == 1) {
            g_hud_hidden = !g_hud_hidden;
            api->hud_hide("dualsense", g_hud_hidden ? 1 : 0);
        }
    }

    // The battery: a warning at 20%, 10% and 5%, again after a charge.
    if (s.battery_warning && info.power == BB_PAD_POWER_BATTERY && info.battery >= 0) {
        for (int at : {5, 10, 20}) {
            if (info.battery <= at && at < g_battery_said) {
                g_battery_said = at;
                char text[64];
                std::snprintf(text, sizeof(text), "Controller battery at %d%%", info.battery);
                api->show_message(text, 4.0f);
                break;
            }
        }
    } else if (info.power == BB_PAD_POWER_CHARGING || info.power == BB_PAD_POWER_CHARGED) {
        g_battery_said = 101;
    }

    // The game's state.
    BbWorldState w{};
    w.size = sizeof(w);
    const bool have_world = api->world_state(&w) == 0;
    const bool in_world = have_world && (w.flags & BB_WORLD_IN) && !(w.flags & BB_WORLD_LOADING);
    const bool busy = have_world && (w.flags & (BB_WORLD_CUTSCENE | BB_WORLD_MENU));
    std::int64_t hp = 0, max_hp = 0, st = 0, max_st = 0;
    const bool player = in_world && api->player_stat_get("hp", &hp) == 0 && api->player_stat_get("max_hp", &max_hp) == 0 &&
                        api->player_stat_get("stamina", &st) == 0 && api->player_stat_get("max_stamina", &max_st) == 0 &&
                        max_hp > 0;
    const float health = player ? static_cast<float>(hp) / static_cast<float>(max_hp) : 1.0f;
    const float stamina = player && max_st > 0 ? static_cast<float>(st) / static_cast<float>(max_st) : 1.0f;
    const bool dead = player && hp <= 0;
    static int said_state = -1;  // the log's: 0 alive, 1 dead, 2 no hunter
    const int state = !player ? 2 : dead ? 1 : 0;
    if (state != said_state) {
        said_state = state;
        api->log("dualsense: %s - health %lld/%lld, stamina %lld/%lld (%s)",
                 state == 2 ? "no hunter" : state == 1 ? "the hunter is dead" : "the hunter is up", static_cast<long long>(hp),
                 static_cast<long long>(max_hp), static_cast<long long>(st), static_cast<long long>(max_st),
                 info.kind == BB_PAD_KIND_DUALSENSE ? "a DualSense" : "a DualShock 4");
    }
    const bool low = player && !dead && health < 0.3f;

    BbPadOutput o{};
    o.size = sizeof(o);

    // The light bar.
    int rgb[3] = {0, 0, 0};
    if (s.light_bar == 0) {
        if (!player) rgb[0] = 90;  // the title, a load: the hunt's dark red
        else if (dead) rgb[0] = 40;
        else hsv(health * (1.0f / 3.0f), 1.0f, rgb);
    } else if (s.light_bar == 1) {
        rgb[0] = dead ? 40 : 170;
        rgb[2] = dead ? 0 : 8;
    } else if (s.light_bar == 2) {
        rgb[0] = s.red, rgb[1] = s.green, rgb[2] = s.blue;
    }
    float level = static_cast<float>(s.brightness) / 100.0f;
    if (s.pulse && low && s.light_bar != 3) level *= heartbeat(health);
    // Steps of a 32nd, so a beat sends a few dozen changes a second, not one a frame for nothing.
    level = std::round(level * 32.0f) / 32.0f;
    for (int i = 0; i < 3; ++i) o.light[i] = static_cast<std::uint8_t>(std::lround(rgb[i] * level));
    o.set |= BB_PADOUT_LIGHT;

    // The lights under the touchpad.
    if (s.player_leds != 2) {
        o.player_leds = player ? bar(s.player_leds == 0 ? stamina : health) : 0;
        o.set |= BB_PADOUT_PLAYER_LEDS;
    }

    // The gyroscope, and the mute light.
    const bool gyro = s.gyro && g_gyro_toggle && info.has_gyro;
    if (s.mute_led != 2) {
        o.mute_led = s.mute_led == 0 ? (gyro ? 1 : 0) : (low ? 2 : 0);
        o.set |= BB_PADOUT_MUTE_LED;
    }

    // The triggers: loose wherever the hunter is not the player's to move.
    if (s.triggers && player && !dead && !busy) {
        o.set |= BB_PADOUT_TRIGGERS;
        if (s.l2 == 0) trigger_weapon(o.left_trigger, 3, 6, s.strength);
        else if (s.l2 == 1) trigger_feedback(o.left_trigger, 2, s.strength);
        else trigger_off(o.left_trigger);
        if (s.r2 == 0) {
            if (st <= 0) trigger_feedback(o.right_trigger, 0, 8);  // out of stamina: stiff all the way
            else trigger_feedback(o.right_trigger, 3, s.strength > 2 ? s.strength / 2 : 1);
        } else if (s.r2 == 1) {
            trigger_feedback(o.right_trigger, 2, s.strength);
        } else {
            trigger_off(o.right_trigger);
        }
    }

    o.rumble_scale = static_cast<float>(s.rumble) / 100.0f;
    o.set |= BB_PADOUT_RUMBLE;

    if (!g_out_sent_set || std::memcmp(&o, &g_out_sent, sizeof(o)) != 0) {
        api->pad_output("dualsense", &o);
        g_out_sent = o;
        g_out_sent_set = true;
    }

    BbPadGyro g{};
    g.size = sizeof(g);
    if (gyro) {
        g.sensitivity = s.gyro_sens;
        g.deadzone = s.gyro_deadzone;
        g.flags = (s.gyro_invert_x ? BB_GYRO_INVERT_X : 0u) | (s.gyro_invert_y ? BB_GYRO_INVERT_Y : 0u) |
                  (s.gyro_axis == 1 ? BB_GYRO_ROLL : s.gyro_axis == 2 ? BB_GYRO_YAW_ROLL : 0u) |
                  (s.gyro_touch_pause ? BB_GYRO_TOUCH_PAUSE : 0u);
    }
    if (!g_gyro_sent_set || std::memcmp(&g, &g_gyro_sent, sizeof(g)) != 0) {
        api->pad_gyro("dualsense", gyro ? &g : nullptr);
        g_gyro_sent = g;
        g_gyro_sent_set = true;
    }
}

void on_option(const char* key, const char* value, void*) {
    read_options();
    if (key && std::strcmp(key, "mute_button") == 0) {
        // The switches the button held go back to where the options have them.
        g_gyro_toggle = true;
        if (g_hud_hidden) api->hud_hide("dualsense", 0);
        g_hud_hidden = false;
    }
    if (key && !*key && !s.on) give_back();
    api->log("dualsense: %s = %s", key && *key ? key : "(plugin)", value ? value : "?");
}

}  // namespace

extern "C" BB_PLUGIN_EXPORT int bb_plugin_image(const BbHostApi* host) {
    api = host;
    if (host->version < 31 || !has_field(offsetof(BbHostApi, pad_gyro))) {
        host->log("dualsense: needs plugin API 31 (pad_output, pad_info, pad_gyro); this host has %u", host->version);
        return 1;
    }
    read_options();
    host->on_option("dualsense", &on_option, nullptr);
    host->on_frame(&on_frame, nullptr);
    host->log("dualsense: %s (light bar %d, triggers %s, gyro %s at %.2f)", s.on ? "on" : "off", s.light_bar,
              s.triggers ? "on" : "off", s.gyro ? "on" : "off", s.gyro_sens);
    return 0;
}
