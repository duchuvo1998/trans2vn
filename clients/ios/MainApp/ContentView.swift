//
//  ContentView.swift
//  Trans2VN MainApp (iOS 15+)
//

import ReplayKit
import SwiftUI
import UIKit

@available(iOS 15.0, *)
struct ContentView: View {
    @ObservedObject var coordinator: AppCoordinator

    var body: some View {
        NavigationView {
            ScrollView {
                VStack(spacing: 16) {
                    statusHeaderCard
                    livePreviewCard
                    controlsCard
                    serverSettingsCard
                    translationSettingsCard
                    safariAndDRMInfoCard
                }
                .padding()
            }
            .background(Color(.systemGroupedBackground))
            .navigationTitle("Trans2VN")
            .navigationBarTitleDisplayMode(.inline)
        }
        .navigationViewStyle(.stack)
    }

    // MARK: - Header Status Card

    private var statusHeaderCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Live Subtitle Overlay")
                        .font(.headline)
                    Text("EN / JA / ZH -> Vietnamese")
                        .font(.caption)
                        .foregroundColor(.secondary)
                }
                Spacer()
                statusBadge(
                    title: coordinator.connectionLabel,
                    active: coordinator.isConnected
                )
            }

            HStack(spacing: 12) {
                Label(
                    coordinator.isBroadcastActive ? "ReplayKit Audio Active" : "ReplayKit Idle",
                    systemImage: coordinator.isBroadcastActive ? "waveform.circle.fill" : "waveform.circle"
                )
                .font(.caption)
                .foregroundColor(coordinator.isBroadcastActive ? .green : .secondary)

                Spacer()

                if !coordinator.latencySummary.isEmpty {
                    Text(coordinator.latencySummary)
                        .font(.caption2.monospacedDigit())
                        .foregroundColor(.secondary)
                }
            }

            if let err = coordinator.lastErrorMessage {
                Text(err)
                    .font(.caption)
                    .foregroundColor(.red)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding()
        .background(Color(.secondarySystemGroupedBackground))
        .cornerRadius(14)
    }

    // MARK: - Live PiP Preview Card

    private var livePreviewCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Floating PiP Banner Preview")
                .font(.subheadline.weight(.semibold))

            ZStack {
                PiPHostView(coordinator: coordinator)
                    .aspectRatio(4.0, contentMode: .fit)
                    .cornerRadius(10)
                    .overlay(
                        RoundedRectangle(cornerRadius: 10)
                            .stroke(Color.white.opacity(0.15), lineWidth: 1)
                    )

                if !coordinator.isSessionActive {
                    VStack(spacing: 4) {
                        Text(coordinator.latestTranslatedText)
                            .font(.callout.weight(.semibold))
                            .foregroundColor(.white)
                            .multilineTextAlignment(.center)
                            .lineLimit(2)
                        if !coordinator.latestSourceText.isEmpty {
                            Text(coordinator.latestSourceText)
                                .font(.caption)
                                .foregroundColor(.white.opacity(0.7))
                                .lineLimit(1)
                        }
                    }
                    .padding(.horizontal, 12)
                }
            }

            if coordinator.drmSilenceDetected {
                HStack(alignment: .top, spacing: 8) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundColor(.orange)
                    Text("DRM-Protected Content (FairPlay DRM) — iOS blocks audio capture from Netflix / Apple TV+ / Disney+.")
                        .font(.caption)
                        .foregroundColor(.orange)
                }
                .padding(10)
                .background(Color.orange.opacity(0.12))
                .cornerRadius(10)
            }
        }
        .padding()
        .background(Color(.secondarySystemGroupedBackground))
        .cornerRadius(14)
    }

    // MARK: - Broadcast & Session Controls

    private var controlsCard: some View {
        VStack(spacing: 12) {
            HStack(spacing: 12) {
                Button(action: { coordinator.toggleSession() }) {
                    HStack {
                        Image(systemName: coordinator.isSessionActive ? "stop.circle.fill" : "play.circle.fill")
                        Text(coordinator.isSessionActive ? "Stop PiP Session" : "Start PiP Session")
                            .fontWeight(.semibold)
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 12)
                }
                .buttonStyle(.borderedProminent)
                .tint(coordinator.isSessionActive ? .red : .accentColor)
            }

            HStack(spacing: 12) {
                BroadcastPickerView()
                    .frame(width: 48, height: 48)
                    .background(Color.accentColor.opacity(0.14))
                    .clipShape(RoundedRectangle(cornerRadius: 12))

                VStack(alignment: .leading, spacing: 2) {
                    Text("System Audio Capture (ReplayKit)")
                        .font(.subheadline.weight(.semibold))
                    Text("Tap the broadcast icon to capture audio from YouTube, TikTok, Bilibili, or Zoom. Video frames are discarded immediately.")
                        .font(.caption)
                        .foregroundColor(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer()
            }
            .padding(10)
            .background(Color(.tertiarySystemGroupedBackground))
            .cornerRadius(12)
        }
        .padding()
        .background(Color(.secondarySystemGroupedBackground))
        .cornerRadius(14)
    }

    // MARK: - Server Settings

    private var serverSettingsCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Translation Server")
                .font(.subheadline.weight(.semibold))

            VStack(alignment: .leading, spacing: 4) {
                Text("WebSocket URL (wss:// or ws://127.0.0.1)")
                    .font(.caption)
                    .foregroundColor(.secondary)
                TextField("wss://your-tunnel.example/ws", text: $coordinator.serverURL)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .keyboardType(.URL)
                    .textFieldStyle(.roundedBorder)
            }

            VStack(alignment: .leading, spacing: 4) {
                Text("Auth Token")
                    .font(.caption)
                    .foregroundColor(.secondary)
                SecureField("TRANS2VN_AUTH_TOKEN", text: $coordinator.authToken)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .textFieldStyle(.roundedBorder)
            }

            VStack(alignment: .leading, spacing: 4) {
                Text("Endpoint Registry URL (Optional Cloudflare Workers KV)")
                    .font(.caption)
                    .foregroundColor(.secondary)
                TextField("https://registry.example/endpoints.json", text: $coordinator.registryURL)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .keyboardType(.URL)
                    .textFieldStyle(.roundedBorder)
            }
        }
        .padding()
        .background(Color(.secondarySystemGroupedBackground))
        .cornerRadius(14)
    }

    // MARK: - Translation Style & Context

    private var translationSettingsCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Translation Context & Vietnamese Style")
                .font(.subheadline.weight(.semibold))

            HStack {
                Text("Source Language")
                Spacer()
                Picker("Source Language", selection: $coordinator.sourceLanguage) {
                    ForEach(SourceLanguageOption.allCases) { option in
                        Text(option.displayName).tag(option)
                    }
                }
                .pickerStyle(.menu)
            }

            Divider()

            HStack {
                Text("Pronoun Style (Register)")
                Spacer()
                Picker("Register", selection: $coordinator.register) {
                    ForEach(AppCoordinator.availableRegisters, id: \.self) { reg in
                        Text(reg).tag(reg)
                    }
                }
                .pickerStyle(.menu)
            }

            Divider()

            HStack {
                Text("Content Domain")
                Spacer()
                Picker("Domain", selection: $coordinator.domain) {
                    ForEach(AppCoordinator.availableDomains, id: \.self) { dom in
                        Text(dom).tag(dom)
                    }
                }
                .pickerStyle(.menu)
            }
        }
        .padding()
        .background(Color(.secondarySystemGroupedBackground))
        .cornerRadius(14)
    }

    // MARK: - Safari & FairPlay Notes

    private var safariAndDRMInfoCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Label("Safari Web Extension (Mode A)", systemImage: "safari")
                .font(.subheadline.weight(.semibold))
            Text("For web videos in Safari, enable Trans2VN under iOS Settings -> Safari -> Extensions to translate YouTube/Bilibili/HLS subtitles directly with Dual Renderer.")
                .font(.caption)
                .foregroundColor(.secondary)

            Divider()

            Label("Privacy & DRM Notice", systemImage: "lock.shield")
                .font(.subheadline.weight(.semibold))
            Text("Trans2VN drops 100% of screen video pixels inside the ReplayKit extension. Apps protected by Apple FairPlay DRM (Netflix, Apple TV+, Disney+) mute system audio at the OS level.")
                .font(.caption)
                .foregroundColor(.secondary)
        }
        .padding()
        .background(Color(.secondarySystemGroupedBackground))
        .cornerRadius(14)
    }

    private func statusBadge(title: String, active: Bool) -> some View {
        HStack(spacing: 6) {
            Circle()
                .fill(active ? Color.green : Color.orange)
                .frame(width: 8, height: 8)
            Text(title)
                .font(.caption.weight(.medium))
                .lineLimit(1)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 5)
        .background((active ? Color.green : Color.orange).opacity(0.15))
        .cornerRadius(20)
    }
}

// MARK: - UIViewRepresentable Bridges

@available(iOS 15.0, *)
private final class PiPContainerUIView: UIView {
    override func layoutSubviews() {
        super.layoutSubviews()
        layer.sublayers?.forEach { $0.frame = bounds }
    }
}

@available(iOS 15.0, *)
private struct PiPHostView: UIViewRepresentable {
    let coordinator: AppCoordinator

    func makeUIView(context: Context) -> PiPContainerUIView {
        let view = PiPContainerUIView()
        view.backgroundColor = UIColor(red: 0.06, green: 0.07, blue: 0.10, alpha: 1.0)
        coordinator.attachPiPHost(view)
        return view
    }

    func updateUIView(_ uiView: PiPContainerUIView, context: Context) {}
}

@available(iOS 15.0, *)
private struct BroadcastPickerView: UIViewRepresentable {
    func makeUIView(context: Context) -> RPSystemBroadcastPickerView {
        let picker = RPSystemBroadcastPickerView(frame: CGRect(x: 0, y: 0, width: 48, height: 48))
        let appBundleID = Bundle.main.bundleIdentifier ?? "com.trans2vn.app"
        picker.preferredExtension = "\(appBundleID).BroadcastExtension"
        picker.showsMicrophoneButton = false
        return picker
    }

    func updateUIView(_ uiView: RPSystemBroadcastPickerView, context: Context) {}
}
