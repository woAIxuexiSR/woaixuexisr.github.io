#!/usr/bin/env ruby
#
# Tabs with `nav_only: true` only add a sidebar link to an existing URL
# (e.g. `/notes/`); they are never written, so they cannot overwrite that page.
Jekyll::Hooks.register :site, :post_read do |site|
  tabs = site.collections['tabs']
  next unless tabs

  tabs.docs.each do |tab|
    next unless tab.data['nav_only']

    tab.define_singleton_method(:write?) { false }
  end
end
