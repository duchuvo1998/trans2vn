//
//  Trans2VNApp.swift
//  Trans2VN MainApp (iOS 15+)
//

import SwiftUI

@available(iOS 15.0, *)
@main
struct Trans2VNApp: App {
    @StateObject private var coordinator = AppCoordinator()

    var body: some Scene {
        WindowGroup {
            ContentView(coordinator: coordinator)
        }
    }
}
